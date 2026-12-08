using System.Drawing.Drawing2D;
using System.Drawing.Imaging;
using Emgu.CV;
using Emgu.CV.CvEnum;
using Emgu.CV.Structure;
using Emgu.CV.Dnn;
using Emgu.CV.Util;
using System.Text.RegularExpressions;

namespace FaceCrop3x4
{
    /// <summary>Các tùy chọn xử lý ảnh thẻ - dùng chung cho giao diện, theo dõi thư mục và dòng lệnh.</summary>
    public class ProcessingOptions
    {
        public int OutputWidth = 2442;
        public int OutputHeight = 3256;
        public double HeadRatio = 0.42;       // 0..1 (đầu chiếm % khung)
        public double VerticalPos = 0.50;     // 0..1 (0.5 = mặt chính giữa khung theo chiều dọc)
        public int Brightness = 0;            // -100..100
        public double SmoothStrength = 0.0;   // 0..1
        public double BlemishStrength = 0.0;  // 0..1
        public bool RemoveBackground = false;
        public Color BackgroundColor = Color.White;
        public bool StripLeadingNumber = true;  // bỏ số thứ tự (STT) ở đầu tên file khi lưu, vd "2425 Vo Anh" -> "Vo Anh"

        public static Color ParseBgColorName(string name) => name.Trim().ToLower() switch
        {
            "lightblue" or "xanh nhạt" or "xanh duong nhat" => Color.FromArgb(179, 214, 255),
            "darkblue" or "xanh đậm" or "xanh duong dam" => Color.FromArgb(0, 90, 160),
            "red" or "đỏ" or "do" => Color.FromArgb(200, 30, 40),
            "gray" or "xám" or "xam" => Color.FromArgb(220, 220, 220),
            _ => Color.White
        };
    }

    /// <summary>Toàn bộ logic nhận diện khuôn mặt, cắt ảnh thẻ và chỉnh sửa (sáng/cà mụn/mịn da/xóa nền).</summary>
    public static class PhotoProcessor
    {
        public static bool HasBgModel => BackgroundRemover.IsLoaded;

        public static void LoadBgModel(string baseDir)
        {
            BackgroundRemover.LoadModel(baseDir);
        }
        // GDI+ (System.Drawing) hỗ trợ đọc sẵn các định dạng này không cần thư viện thêm.
        // Lưu ý: KHÔNG hỗ trợ WebP/HEIC vì .NET/Windows GDI+ mặc định không có codec giải mã 2 định dạng này —
        // nếu cần, phải cài thêm codec hệ thống hoặc thư viện ngoài (ví dụ ImageSharp), có thể làm ở bản sau.
        public static readonly string[] ImageExtensions = { ".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff" };

        // =====================================================================
        // NẠP MODEL
        // =====================================================================

        // Nạp bằng overload nhận byte[] (đọc file bằng .NET rồi đưa thẳng nội dung cho OpenCV) thay vì
        // overload nhận đường dẫn (string): OpenCV lõi (C++) mở file theo bảng mã ANSI trên Windows,
        // nên nếu thư mục cài đặt có dấu tiếng Việt/ký tự Unicode (rất hay gặp, vd "C:\Users\Trường\...")
        // thì ReadNetFromCaffe(string,string) sẽ đọc thất bại HOÀN TOÀN ÂM THẦM (không throw exception),
        // trả về 1 Net "rỗng" bên trong -> lỗi chỉ lộ ra sau, khi gọi Forward() detect ảnh, với thông báo
        // "OpenCV: !empty()" khó hiểu. Dùng byte[] thì không còn phụ thuộc gì vào đường dẫn nữa.
        public static Net? LoadFaceNet(string baseDir)
        {
            string prototxtPath = Path.Combine(baseDir, "deploy.prototxt");
            string caffemodelPath = Path.Combine(baseDir, "res10_300x300_ssd_iter_140000.caffemodel");
            if (!File.Exists(prototxtPath) || !File.Exists(caffemodelPath)) return null;
            try
            {
                byte[] prototxtBytes = File.ReadAllBytes(prototxtPath);
                byte[] caffemodelBytes = File.ReadAllBytes(caffemodelPath);
                return DnnInvoke.ReadNetFromCaffe(prototxtBytes, caffemodelBytes);
            }
            catch { return null; }
        }

        // CascadeClassifier của Emgu.CV chỉ nhận đường dẫn (không có overload byte[] cho định dạng
        // Haar cascade cũ), nên vẫn phải truyền path -> áp dụng ToAsciiSafePath bên dưới để né đúng lỗi
        // ANSI-path như trên. Bọc thêm try/catch để nếu máy nào đó (hiếm) vẫn load lỗi thì trả về null
        // thay vì giữ lại 1 cascade "rỗng" sẽ làm DetectMultiScale ném lỗi "OpenCV: !empty()" sau này.
        public static CascadeClassifier? LoadCascade(string baseDir)
        {
            string cascadePath = Path.Combine(baseDir, "haarcascade_frontalface_default.xml");
            if (!File.Exists(cascadePath)) return null;
            try { return new CascadeClassifier(ToAsciiSafePath(cascadePath)); }
            catch { return null; }
        }

        [System.Runtime.InteropServices.DllImport("kernel32.dll", CharSet = System.Runtime.InteropServices.CharSet.Unicode, SetLastError = true)]
        private static extern int GetShortPathName(string lpszLongPath, System.Text.StringBuilder lpszShortPath, int cchBuffer);

        // Chuyển 1 đường dẫn có ký tự ngoài ASCII (dấu tiếng Việt...) sang dạng "đường dẫn ngắn" 8.3
        // kiểu Windows (vd "TRUONG~1"), vốn LUÔN chỉ gồm ký tự ASCII, để các hàm gốc OpenCV (C++) đọc
        // path theo ANSI vẫn mở được file. File đích phải đã tồn tại sẵn trên đĩa thì mới lấy được short
        // path. Nếu máy tắt tính năng short-name (hiếm, thường do IT/policy) thì trả về path gốc,
        // không làm hỏng thêm gì so với trước.
        private static string ToAsciiSafePath(string path)
        {
            if (path.All(c => c < 128)) return path;
            var sb = new System.Text.StringBuilder(260);
            int len = GetShortPathName(path, sb, sb.Capacity);
            return len > 0 && len < sb.Capacity ? sb.ToString() : path;
        }

        // =====================================================================
        // XỬ LÝ 1 FILE - DÙNG CHUNG CHO UI / WATCH-FOLDER / CLI
        // =====================================================================

        public static (bool ok, string message, string? outputPath) ProcessFile(
            string inputPath, string outputDir, Net? faceNet, CascadeClassifier? cascade, ProcessingOptions opt)
        {
            try
            {
                var face = DetectLargestFace(inputPath, faceNet, cascade);
                if (face == null) return (false, "Không tìm thấy khuôn mặt", null);

                using var src = LoadBitmapNoLock(inputPath);
                using var result = CropIdPhoto(src, face.Value, opt.OutputWidth, opt.OutputHeight,
                    opt.VerticalPos, opt.HeadRatio, opt.Brightness, opt.SmoothStrength, opt.BlemishStrength,
                    opt.RemoveBackground, opt.BackgroundColor);

                Directory.CreateDirectory(outputDir);
                // Luôn xuất ra đúng định dạng JPG thật sự (đổi đuôi file, không giữ đuôi gốc .png/.bmp/...),
                // tránh tình trạng file mang tên .png nhưng bên trong lại là dữ liệu JPEG.
                string baseName = Path.GetFileNameWithoutExtension(inputPath);
                if (opt.StripLeadingNumber) baseName = StripLeadingNumber(baseName);
                string outPath = Path.Combine(outputDir, baseName + ".jpg");
                // Nếu bỏ số làm 2 ảnh khác nhau ra trùng tên (vd "2425 Vo Anh" và "9981 Vo Anh" cùng
                // còn lại "Vo Anh"), tự thêm hậu tố (2), (3)... để không bị ghi đè mất ảnh.
                outPath = MakeUniqueOutputPath(outPath);
                SaveAsJpeg(result, outPath, quality: 92);
                return (true, "OK", outPath);
            }
            catch (Exception ex)
            {
                return (false, ex.Message, null);
            }
        }

        // Bỏ số thứ tự (STT) ở đầu tên file, ví dụ "2425 Võ Anh Thành" -> "Võ Anh Thành",
        // "1 - Nguyễn Huy" -> "Nguyễn Huy", "01_Tran Van A" -> "Tran Van A".
        // Chỉ bỏ khi số đứng đầu có dấu cách/gạch ngang/gạch dưới/dấu chấm theo sau (bắt buộc có ít
        // nhất 1 ký tự phân cách) - nhờ vậy tên file thuần số như "12345.jpg" sẽ được giữ nguyên
        // thay vì bị xóa sạch thành tên rỗng.
        public static string StripLeadingNumber(string fileNameNoExt)
        {
            var match = Regex.Match(fileNameNoExt, @"^\s*\d+[\s\-_\.]+");
            if (!match.Success) return fileNameNoExt;
            string stripped = fileNameNoExt.Substring(match.Length).Trim();
            return stripped.Length > 0 ? stripped : fileNameNoExt;
        }

        // Nếu đường dẫn xuất ra đã tồn tại (thường do 2 ảnh khác nhau bị trùng tên sau khi bỏ số
        // thứ tự ở đầu), tự thêm hậu tố " (2)", " (3)"... để không ghi đè mất ảnh trước đó.
        private static string MakeUniqueOutputPath(string path)
        {
            if (!File.Exists(path)) return path;
            string dir = Path.GetDirectoryName(path) ?? "";
            string name = Path.GetFileNameWithoutExtension(path);
            string ext = Path.GetExtension(path);
            int i = 2;
            string candidate;
            do
            {
                candidate = Path.Combine(dir, $"{name} ({i}){ext}");
                i++;
            } while (File.Exists(candidate));
            return candidate;
        }

        // Bitmap.Save(path, ImageFormat.Jpeg) mặc định nén ở chất lượng khá thấp (~75%), không phù hợp cho
        // ảnh thẻ cần in ấn rõ nét. Hàm này cho phép chỉ định chất lượng nén JPEG rõ ràng.
        public static void SaveAsJpeg(Bitmap bmp, string path, long quality = 92)
        {
            ImageCodecInfo? jpegCodec = ImageCodecInfo.GetImageEncoders()
                .FirstOrDefault(c => c.FormatID == ImageFormat.Jpeg.Guid);

            if (jpegCodec == null)
            {
                // Trường hợp cực hiếm hệ thống thiếu codec JPEG chuẩn: vẫn lưu được, chỉ là không tùy chỉnh được chất lượng
                bmp.Save(path, ImageFormat.Jpeg);
                return;
            }

            using var encParams = new EncoderParameters(1);
            encParams.Param[0] = new EncoderParameter(Encoder.Quality, Math.Clamp(quality, 1, 100));
            bmp.Save(path, jpegCodec, encParams);
        }

        // Đọc toàn bộ ảnh vào bộ nhớ (không giữ khóa file gốc), tránh lỗi "generic error in GDI+"
        // khi lưu kết quả đè lên đúng thư mục/tên file ảnh gốc.
        // Đồng thời tự xoay ảnh theo cờ EXIF Orientation (nhiều điện thoại/máy ảnh chụp dọc nhưng
        // KHÔNG xoay pixel thật, chỉ ghi cờ Orientation vào metadata) - nếu không xử lý, ảnh gốc
        // và kết quả cắt ra sẽ bị lệch/nằm ngang so với hướng người chụp thực tế.
        //
        // QUAN TRỌNG: Đọc cờ Orientation trực tiếp từ MẢNG BYTE GỐC của file (hàm ReadExifOrientation
        // bên dưới) thay vì dựa vào Bitmap.PropertyItems của .NET. Lý do: hành vi giữ/mất PropertyItems
        // qua các thao tác Bitmap (đặc biệt là clone bằng constructor new Bitmap(Image)) không nhất quán
        // giữa các phiên bản .NET/hệ điều hành - nếu bị mất, ảnh sẽ hoàn toàn KHÔNG được xoay dù file
        // có cờ Orientation hợp lệ, gây ra đúng lỗi "ảnh vẫn xoay ngang" mà không có thông báo lỗi nào.
        public static Bitmap LoadBitmapNoLock(string path)
        {
            byte[] bytes = File.ReadAllBytes(path);
            int orientation = ReadExifOrientation(bytes);

            using var ms = new MemoryStream(bytes);
            using var temp = new Bitmap(ms);
            var bmp = new Bitmap(temp); // clone để hoàn toàn tách khỏi MemoryStream/file gốc
            ApplyExifOrientation(bmp, orientation);
            return bmp;
        }

        // Đọc cờ EXIF Orientation (tag 0x0112) trực tiếp từ byte JPEG gốc bằng cách duyệt qua các
        // marker segment APP1 (0xFFE1) chứa dữ liệu EXIF, không phụ thuộc vào Bitmap.PropertyItems.
        // Trả về 1 (bình thường/không cần xoay) nếu không tìm thấy hoặc file không phải JPEG chứa EXIF.
        private static int ReadExifOrientation(byte[] jpegBytes)
        {
            try
            {
                if (jpegBytes.Length < 4 || jpegBytes[0] != 0xFF || jpegBytes[1] != 0xD8) return 1; // không phải JPEG

                int pos = 2;
                while (pos + 4 <= jpegBytes.Length)
                {
                    if (jpegBytes[pos] != 0xFF) break;
                    byte marker = jpegBytes[pos + 1];
                    if (marker == 0xD8 || marker == 0xD9) { pos += 2; continue; } // SOI/EOI, không có payload
                    if (marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7)) { pos += 2; continue; } // marker rỗng

                    int segLen = (jpegBytes[pos + 2] << 8) | jpegBytes[pos + 3];
                    if (segLen < 2 || pos + 2 + segLen > jpegBytes.Length) break;

                    if (marker == 0xE1) // APP1 - nơi chứa EXIF
                    {
                        int exifStart = pos + 4;
                        // Kiểm tra header "Exif\0\0"
                        if (exifStart + 6 <= jpegBytes.Length &&
                            jpegBytes[exifStart] == 'E' && jpegBytes[exifStart + 1] == 'x' &&
                            jpegBytes[exifStart + 2] == 'i' && jpegBytes[exifStart + 3] == 'f')
                        {
                            int tiffStart = exifStart + 6;
                            if (tiffStart + 8 > jpegBytes.Length) return 1;

                            bool littleEndian = jpegBytes[tiffStart] == 'I' && jpegBytes[tiffStart + 1] == 'I';
                            int ReadU16(int p) => littleEndian
                                ? jpegBytes[p] | (jpegBytes[p + 1] << 8)
                                : (jpegBytes[p] << 8) | jpegBytes[p + 1];
                            int ReadU32(int p) => littleEndian
                                ? jpegBytes[p] | (jpegBytes[p + 1] << 8) | (jpegBytes[p + 2] << 16) | (jpegBytes[p + 3] << 24)
                                : (jpegBytes[p] << 24) | (jpegBytes[p + 1] << 16) | (jpegBytes[p + 2] << 8) | jpegBytes[p + 3];

                            int ifd0Offset = ReadU32(tiffStart + 4);
                            int ifd0Start = tiffStart + ifd0Offset;
                            if (ifd0Start + 2 > jpegBytes.Length) return 1;

                            int entryCount = ReadU16(ifd0Start);
                            for (int i = 0; i < entryCount; i++)
                            {
                                int entryOffset = ifd0Start + 2 + i * 12;
                                if (entryOffset + 12 > jpegBytes.Length) break;
                                int tag = ReadU16(entryOffset);
                                if (tag == ExifOrientationId)
                                {
                                    int value = ReadU16(entryOffset + 8);
                                    return value >= 1 && value <= 8 ? value : 1;
                                }
                            }
                        }
                        return 1; // có APP1 nhưng không phải EXIF hoặc không có tag Orientation
                    }

                    pos += 2 + segLen;
                }
            }
            catch
            {
                // Dữ liệu EXIF lỗi/không chuẩn: bỏ qua, coi như không cần xoay thay vì crash
            }
            return 1;
        }

        // ID chuẩn EXIF cho tag Orientation
        private const int ExifOrientationId = 0x0112;

        // Xoay/lật Bitmap theo giá trị Orientation đã đọc được (1..8, xem hàm ReadExifOrientation).
        private static void ApplyExifOrientation(Bitmap bmp, int orientation)
        {
            switch (orientation)
            {
                case 2: bmp.RotateFlip(RotateFlipType.RotateNoneFlipX); break;
                case 3: bmp.RotateFlip(RotateFlipType.Rotate180FlipNone); break;
                case 4: bmp.RotateFlip(RotateFlipType.Rotate180FlipX); break;
                case 5: bmp.RotateFlip(RotateFlipType.Rotate90FlipX); break;
                case 6: bmp.RotateFlip(RotateFlipType.Rotate90FlipNone); break;
                case 7: bmp.RotateFlip(RotateFlipType.Rotate270FlipX); break;
                case 8: bmp.RotateFlip(RotateFlipType.Rotate270FlipNone); break;
                default: break; // 1 hoặc giá trị không xác định: giữ nguyên, không cần xoay
            }
        }

        // =====================================================================
        // NHẬN DIỆN KHUÔN MẶT
        // =====================================================================

        // CvInvoke.Imread (cv::imread gốc của OpenCV) đọc đường dẫn theo bảng mã ANSI trên Windows,
        // nên gặp tên file có dấu tiếng Việt / ký tự Unicode sẽ đọc thất bại và trả về Mat rỗng
        // (dẫn tới lỗi "OpenCV: !empty()" ở các bước sau). Đọc byte qua .NET (vốn xử lý Unicode tốt)
        // rồi mới đưa cho OpenCV giải mã bằng Imdecode để tránh hẳn vấn đề này.
        //
        // QUAN TRỌNG: Đi qua LoadBitmapNoLock (thay vì Imdecode thẳng từ bytes gốc) để ảnh dùng nhận diện
        // khuôn mặt và ảnh dùng để crop (trong ProcessFile) LUÔN cùng một hướng đã xoay theo EXIF.
        // Nếu 2 nơi đọc ảnh khác cách nhau, khuôn mặt detect trên ảnh chưa xoay còn khung crop lại
        // áp lên ảnh đã xoay (hoặc ngược lại) sẽ khiến ảnh thẻ ra bị lệch/nằm ngang không đúng vị trí.
        private static Mat ImreadUnicodeSafe(string path)
        {
            using Bitmap bmp = LoadBitmapNoLock(path); // đã tự xoay đúng theo EXIF Orientation
            return BitmapToMat(bmp);
        }

        // Model DNN (Emgu.CV Net) và CascadeClassifier của OpenCV KHÔNG an toàn khi gọi đồng thời từ nhiều luồng.
        // Vì watch-folder/CLI có thể xử lý nhiều ảnh song song (mỗi ảnh 1 Task), nếu không khóa lại,
        // 2 luồng cùng gọi SetInput()/Forward() trên cùng 1 Net sẽ giẫm chân nhau, gây lỗi "OpenCV: !empty()"
        // ngẫu nhiên. Khóa toàn bộ bước nhận diện đảm bảo tại 1 thời điểm chỉ 1 luồng được dùng model.
        private static readonly object _detectLock = new();

        public static Rectangle? DetectLargestFace(string imagePath, Net? faceNet, CascadeClassifier? cascade)
        {
            using Mat image = ImreadUnicodeSafe(imagePath);
            if (image.IsEmpty) return null;

            lock (_detectLock)
            {
                // --- Ưu tiên: nhận diện bằng DNN (chính xác cao, ít nhận nhầm hơn Haar Cascade) ---
                // Bọc try/catch: nếu model DNN gặp lỗi (vd 1 file ảnh đặc biệt làm OpenCV ném lỗi nội bộ)
                // thì rớt xuống dùng Haar Cascade dự phòng thay vì làm hỏng luôn cả việc xử lý file này.
                if (faceNet != null)
                {
                    Rectangle? dnnFace = null;
                    try { dnnFace = DetectFaceDnn(image, faceNet); } catch { /* rớt xuống Haar bên dưới */ }
                    if (dnnFace != null) return dnnFace;
                }

                // --- Dự phòng: Haar Cascade (dùng khi DNN không tìm thấy, ví dụ mặt nghiêng nhiều) ---
                if (cascade != null)
                {
                    try { return DetectFaceHaar(image, cascade); }
                    catch { return null; }
                }

                return null;
            }
        }

        private static Rectangle? DetectFaceDnn(Mat image, Net faceNet, float confidenceThreshold = 0.5f)
        {
            int imgW = image.Width, imgH = image.Height;

            using Mat blob = DnnInvoke.BlobFromImage(
                image, 1.0, new Size(300, 300), new MCvScalar(104, 177, 123), swapRB: false, crop: false);

            faceNet.SetInput(blob);
            using Mat detections = faceNet.Forward();

            // Kết quả có shape [1, 1, N, 7]: mỗi dòng là [_, classId, confidence, x1,y1,x2,y2] (tọa độ chuẩn hóa 0..1)
            float[,,,] data = (float[,,,])detections.GetData();
            int numDetections = data.GetLength(2);

            Rectangle? best = null;
            float bestConfidence = confidenceThreshold;

            for (int i = 0; i < numDetections; i++)
            {
                float confidence = data[0, 0, i, 2];
                if (confidence < bestConfidence) continue;

                float x1 = data[0, 0, i, 3] * imgW;
                float y1 = data[0, 0, i, 4] * imgH;
                float x2 = data[0, 0, i, 5] * imgW;
                float y2 = data[0, 0, i, 6] * imgH;

                x1 = Math.Max(0, x1); y1 = Math.Max(0, y1);
                x2 = Math.Min(imgW, x2); y2 = Math.Min(imgH, y2);
                if (x2 <= x1 || y2 <= y1) continue;

                bestConfidence = confidence;
                best = new Rectangle((int)x1, (int)y1, (int)(x2 - x1), (int)(y2 - y1));
            }

            return best;
        }

        private static Rectangle? DetectFaceHaar(Mat image, CascadeClassifier cascade)
        {
            using Mat gray = new Mat();
            CvInvoke.CvtColor(image, gray, ColorConversion.Bgr2Gray);
            CvInvoke.EqualizeHist(gray, gray);

            int minDim = (int)(Math.Min(gray.Width, gray.Height) * 0.18);
            minDim = Math.Max(minDim, 40);

            Rectangle[] faces = cascade.DetectMultiScale(
                gray, scaleFactor: 1.1, minNeighbors: 9, minSize: new Size(minDim, minDim));

            if (faces.Length == 0) return null;
            return faces.OrderByDescending(f => f.Width * f.Height).First();
        }

        // =====================================================================
        // CẮT ẢNH THẺ, MẶT LÀM TRUNG TÂM
        // =====================================================================

        public static Bitmap CropIdPhoto(Bitmap src, Rectangle face, int outW, int outH,
            double verticalPosRatio = 0.5, double headRatio = 0.42,
            int brightness = 0, double smoothStrength = 0.0, double blemishStrength = 0.0,
            bool removeBg = false, Color bgColor = default)
        {
            double fx = face.X, fy = face.Y, fw = face.Width, fh = face.Height;
            double faceCx = fx + fw / 2.0;
            double faceCy = fy + fh / 2.0;

            double cropH = fh / headRatio;
            double cropW = cropH * outW / outH;

            // Tâm mặt được đặt tại verticalPosRatio (0.5 = chính giữa khung theo chiều dọc)
            double top = faceCy - verticalPosRatio * cropH;
            double left = faceCx - cropW / 2.0;
            double bottom = top + cropH;
            double right = left + cropW;

            Color targetBg = bgColor == default ? Color.White : bgColor;
            using Mat srcMat = BitmapToMat(src);

            // Đường dẫn chất lượng cao khi có AI tách nền ONNX:
            // Chạy AI trên vùng ảnh thật (không kéo giãn biên giả trước khi AI chạy để tránh AI giữ lại sọc kéo giãn),
            // đồng thời tự co khung nhẹ nếu ảnh gốc bị cắt sát vai/ngực để không tạo viền sọc nhân tạo.
            if (removeBg && BackgroundRemover.IsLoaded)
            {
                var srcBounds = new Rectangle(0, 0, src.Width, src.Height);
                int roiL = Math.Max(0, (int)Math.Floor(left));
                int roiT = Math.Max(0, (int)Math.Floor(top));
                int roiR = Math.Min(src.Width, (int)Math.Ceiling(right));
                int roiB = Math.Min(src.Height, (int)Math.Ceiling(bottom));
                var roiRect = (roiR > roiL && roiB > roiT)
                    ? new Rectangle(roiL, roiT, roiR - roiL, roiB - roiT)
                    : srcBounds;

                using Mat roiMat = new Mat(srcMat, roiRect);
                using Mat? alphaRoi = BackgroundRemover.PredictAlphaMask(roiMat);
                if (alphaRoi != null)
                {
                    // Nếu khung crop tràn ra ngoài cạnh trái/phải/dưới tại nơi áo/vai chạm mép ảnh gốc,
                    // tự thu gọn khung tối đa đến headRatio 58% để mép vai/áo vừa khít khung mà không bị sọc kéo giãn.
                    double minScale = Math.Min(1.0, headRatio / Math.Max(headRatio, 0.58));
                    double fitScale = 1.0;

                    if (left < 0 && roiRect.X == 0 && faceCx > 0 && BackgroundRemover.EdgeHasForeground(alphaRoi, EdgeSide.Left))
                        fitScale = Math.Min(fitScale, (2.0 * faceCx) / cropW);

                    if (right > src.Width && roiRect.Right == src.Width && faceCx < src.Width && BackgroundRemover.EdgeHasForeground(alphaRoi, EdgeSide.Right))
                        fitScale = Math.Min(fitScale, (2.0 * (src.Width - faceCx)) / cropW);

                    if (bottom > src.Height && roiRect.Bottom == src.Height && faceCy < src.Height && verticalPosRatio < 0.99 &&
                        BackgroundRemover.EdgeHasForeground(alphaRoi, EdgeSide.Bottom))
                        fitScale = Math.Min(fitScale, (src.Height - faceCy) / ((1.0 - verticalPosRatio) * cropH));

                    fitScale = Math.Clamp(fitScale, minScale, 1.0);
                    if (fitScale < 0.999)
                    {
                        cropH *= fitScale;
                        cropW *= fitScale;
                        top = faceCy - verticalPosRatio * cropH;
                        left = faceCx - cropW / 2.0;
                    }

                    int reqLeft = (int)Math.Round(left);
                    int reqTop = (int)Math.Round(top);
                    int reqW = Math.Max(1, (int)Math.Round(cropW));
                    int reqH = Math.Max(1, (int)Math.Round(cropH));

                    var reqRect = new Rectangle(reqLeft, reqTop, reqW, reqH);
                    var innerRect = Rectangle.Intersect(reqRect, roiRect);

                    if (innerRect.Width > 0 && innerRect.Height > 0)
                    {
                        int pLeft = innerRect.X - reqLeft;
                        int pTop = innerRect.Y - reqTop;
                        int pRight = reqRect.Right - innerRect.Right;
                        int pBottom = reqRect.Bottom - innerRect.Bottom;

                        var alphaSubRect = new Rectangle(
                            innerRect.X - roiRect.X, innerRect.Y - roiRect.Y,
                            innerRect.Width, innerRect.Height);

                        using Mat innerSrc = new Mat(srcMat, innerRect);
                        using Mat innerAlpha = new Mat(alphaRoi, alphaSubRect);
                        var faceInInner = new Rectangle(
                            (int)Math.Round(fx - innerRect.X),
                            (int)Math.Round(fy - innerRect.Y),
                            (int)Math.Round(fw), (int)Math.Round(fh));

                        using Mat retouchedInner = ApplyRetouchMat(innerSrc, brightness, smoothStrength, blemishStrength, faceInInner);
                        using Mat compositedInner = BackgroundRemover.CompositeMatWithDecontamination(retouchedInner, innerAlpha, targetBg);
                        using Mat paddedMat = BackgroundRemover.PadCompositedBorder(compositedInner, pTop, pBottom, pLeft, pRight, targetBg);
                        using Bitmap finalBmp = MatToBitmap(paddedMat);

                        return ResizeToOutput(finalBmp, outW, outH);
                    }
                }
            }

            // Đường dẫn dự phòng (không bật xóa nền hoặc không có model ONNX)
            int padLeft = (int)Math.Ceiling(Math.Max(0, -left));
            int padTop = (int)Math.Ceiling(Math.Max(0, -top));
            int padRight = (int)Math.Ceiling(Math.Max(0, right - src.Width));
            int padBottom = (int)Math.Ceiling(Math.Max(0, bottom - src.Height));

            int canvasW = src.Width + padLeft + padRight;
            int canvasH = src.Height + padTop + padBottom;

            using Mat canvasMat = new Mat();
            BorderType bType = removeBg ? BorderType.Replicate : BorderType.Constant;
            MCvScalar bVal = removeBg ? new MCvScalar(0, 0, 0) : new MCvScalar(255, 255, 255);
            CvInvoke.CopyMakeBorder(srcMat, canvasMat, padTop, padBottom, padLeft, padRight, bType, bVal);

            int cropLeft = Math.Max(0, Math.Min((int)Math.Round(left + padLeft), canvasW - 1));
            int cropTop = Math.Max(0, Math.Min((int)Math.Round(top + padTop), canvasH - 1));
            int cropW2 = Math.Min((int)Math.Round(cropW), canvasW - cropLeft);
            int cropH2 = Math.Min((int)Math.Round(cropH), canvasH - cropTop);

            var cropRect = new Rectangle(cropLeft, cropTop, cropW2, cropH2);
            using Mat croppedMat = new Mat(canvasMat, cropRect);
            using Bitmap cropped = MatToBitmap(croppedMat);

            var faceInCrop = new Rectangle(
                (int)Math.Round(fx + padLeft - cropLeft),
                (int)Math.Round(fy + padTop - cropTop),
                (int)Math.Round(fw), (int)Math.Round(fh));

            using Bitmap retouched = ApplyRetouch(cropped, brightness, smoothStrength, blemishStrength, faceInCrop);
            using Bitmap composited = removeBg ? RemoveBackgroundGrabCut(retouched, targetBg) : new Bitmap(retouched);
            return ResizeToOutput(composited, outW, outH);
        }

        private static Bitmap ResizeToOutput(Bitmap src, int outW, int outH)
        {
            var result = new Bitmap(outW, outH);
            using (var g2 = Graphics.FromImage(result))
            {
                g2.InterpolationMode = InterpolationMode.HighQualityBicubic;
                g2.DrawImage(src, 0, 0, outW, outH);
            }
            return result;
        }

        // Chỉnh sáng (+/-), cà mụn (inpainting các đốm nhỏ trên da) và làm mịn da bằng bilateral filter
        // (giữ nét mắt/mũi/miệng, không bị "nhựa" như blur thường)
        private static Bitmap ApplyRetouch(Bitmap input, int brightness, double smoothStrength,
            double blemishStrength, Rectangle faceRegion)
        {
            if (brightness == 0 && smoothStrength <= 0 && blemishStrength <= 0)
                return new Bitmap(input);

            using Mat srcMat = BitmapToMat(input);
            using Mat retouched = ApplyRetouchMat(srcMat, brightness, smoothStrength, blemishStrength, faceRegion);
            return MatToBitmap(retouched);
        }

        private static Mat ApplyRetouchMat(Mat input, int brightness, double smoothStrength,
            double blemishStrength, Rectangle faceRegion)
        {
            Mat mat = input.Clone();
            if (brightness == 0 && smoothStrength <= 0 && blemishStrength <= 0)
                return mat;

            if (blemishStrength > 0 && faceRegion.Width > 0 && faceRegion.Height > 0)
            {
                using Mat deblemished = RemoveBlemishes(mat, faceRegion);
                CvInvoke.AddWeighted(deblemished, blemishStrength, mat, 1.0 - blemishStrength, 0, mat);
            }

            if (brightness != 0)
            {
                mat.ConvertTo(mat, DepthType.Cv8U, 1.0, brightness);
            }

            if (smoothStrength > 0)
            {
                using Mat smoothed = new Mat();
                // d=9, sigmaColor/sigmaSpace=60: mịn da vừa phải, vẫn giữ được nét gương mặt
                CvInvoke.BilateralFilter(mat, smoothed, 9, 60, 60);
                // Pha trộn giữa ảnh gốc và ảnh đã làm mịn theo % người dùng chọn, tránh mịn quá đà mất tự nhiên
                CvInvoke.AddWeighted(smoothed, smoothStrength, mat, 1.0 - smoothStrength, 0, mat);
            }

            return mat;
        }

        // Phát hiện các đốm nhỏ (mụn, tàn nhang, vết thâm) trong vùng mặt bằng phép "blackhat" hình thái học,
        // sau đó dùng inpainting (Telea) để "vá" các vùng này một cách tự nhiên, không làm mờ toàn bộ ảnh.
        private static Mat RemoveBlemishes(Mat colorMat, Rectangle faceRegion)
        {
            using Mat gray = new Mat();
            CvInvoke.CvtColor(colorMat, gray, ColorConversion.Bgr2Gray);

            using Mat kernel = CvInvoke.GetStructuringElement(ElementShape.Ellipse, new Size(9, 9), new Point(-1, -1));
            using Mat blackhat = new Mat();
            CvInvoke.MorphologyEx(gray, blackhat, MorphOp.Blackhat, kernel, new Point(-1, -1), 1,
                BorderType.Reflect, default);

            using Mat spotMask = new Mat();
            CvInvoke.Threshold(blackhat, spotMask, 10, 255, ThresholdType.Binary);

            // Chỉ áp dụng trong vùng khuôn mặt (hình elip mở rộng nhẹ), tránh ảnh hưởng tóc/nền/quần áo
            using Mat faceMask = new Mat(gray.Size, DepthType.Cv8U, 1);
            faceMask.SetTo(new MCvScalar(0));
            int cx = faceRegion.X + faceRegion.Width / 2;
            int cy = faceRegion.Y + faceRegion.Height / 2;
            int ax = Math.Max(1, (int)(faceRegion.Width * 0.65));
            int ay = Math.Max(1, (int)(faceRegion.Height * 0.75));
            CvInvoke.Ellipse(faceMask, new Point(cx, cy), new Size(ax, ay), 0, 0, 360, new MCvScalar(255), -1);

            using Mat limitedMask = new Mat();
            CvInvoke.BitwiseAnd(spotMask, faceMask, limitedMask);

            using Mat dilated = new Mat();
            CvInvoke.Dilate(limitedMask, dilated, kernel, new Point(-1, -1), 1, BorderType.Reflect, default);

            Mat result = new Mat();
            CvInvoke.Inpaint(colorMat, dilated, result, 3, InpaintType.Telea);
            return result;
        }

        // Xóa nền bằng AI ONNX Runtime (MODNet/RMBG-1.4/BiRefNet + Guided Filter + Khử viền màu),
        // dự phòng GrabCut nếu không có file model ONNX.
        private static Bitmap RemoveBackground(Bitmap input, Color bgColor)
        {
            if (BackgroundRemover.IsLoaded)
            {
                try
                {
                    using Mat src = BitmapToMat(input);
                    using Mat? alphaMask = BackgroundRemover.PredictAlphaMask(src);
                    if (alphaMask != null)
                        return BackgroundRemover.CompositeWithDecontamination(src, alphaMask, bgColor);
                }
                catch
                {
                    // Rớt xuống GrabCut bên dưới nếu inference lỗi bất ngờ
                }
            }
            return RemoveBackgroundGrabCut(input, bgColor);
        }
        private static Bitmap RemoveBackgroundGrabCut(Bitmap input, Color bgColor)
        {
            using Mat src = BitmapToMat(input);
            if (src.Width < 10 || src.Height < 10) return new Bitmap(input);

            // GrabCut rất nặng, thời gian chạy tỉ lệ với số pixel. Ảnh thẻ xuất ra có thể to (hàng nghìn
            // px mỗi chiều) trong khi việc tách chủ thể/nền chỉ cần "đủ gọn quanh đầu-vai" chứ không cần
            // chi tiết từng pixel => chạy GrabCut trên 1 bản thu nhỏ (cạnh dài nhất ~500px) cho nhanh gấp
            // nhiều lần, rồi phóng to mask kết quả lại đúng kích thước gốc. Biên mask sau đó vẫn được làm
            // mềm bằng GaussianBlur như cũ nên không bị răng cưa dù mask được phóng to.
            const int maxWorkDim = 500;
            double scale = Math.Min(1.0, maxWorkDim / (double)Math.Max(src.Width, src.Height));
            bool downscaled = scale < 1.0;
            Size workSize = downscaled
                ? new Size(Math.Max(1, (int)Math.Round(src.Width * scale)), Math.Max(1, (int)Math.Round(src.Height * scale)))
                : src.Size;

            using Mat work = new Mat();
            if (downscaled) CvInvoke.Resize(src, work, workSize, 0, 0, Inter.Area);
            else src.CopyTo(work);

            using Mat mask = new Mat(work.Size, DepthType.Cv8U, 1);
            mask.SetTo(new MCvScalar(0));
            using Mat bgdModel = new Mat();
            using Mat fgdModel = new Mat();

            int marginX = (int)(work.Width * 0.05);
            int marginY = (int)(work.Height * 0.03);
            var rect = new Rectangle(marginX, marginY,
                Math.Max(1, work.Width - marginX * 2), Math.Max(1, work.Height - marginY * 2));

            try
            {
                // iterCount giảm 4 -> 3: ảnh làm việc giờ đã nhỏ nên vẫn đủ hội tụ, đỡ tốn thêm thời gian
                CvInvoke.GrabCut(work, mask, rect, bgdModel, fgdModel, 3, GrabcutInitType.InitWithRect);
            }
            catch
            {
                // Nếu GrabCut lỗi (ảnh quá nhỏ, không đủ dữ liệu...), giữ nguyên ảnh gốc thay vì crash
                return new Bitmap(input);
            }

            // Giá trị mask: 0=chắc nền, 1=chắc chủ thể, 2=có thể nền, 3=có thể chủ thể
            // (1 và 3 đều có bit thấp nhất = 1) => dùng AND với 1 để lấy vùng chủ thể
            using Mat fgBit = new Mat();
            CvInvoke.BitwiseAnd(mask, new ScalarArray(1), fgBit);
            using Mat fgMaskSmall = new Mat();
            CvInvoke.Threshold(fgBit, fgMaskSmall, 0, 255, ThresholdType.Binary);

            // Phóng mask về đúng kích thước ảnh gốc (nếu lúc nãy có thu nhỏ) để bước blend bên dưới
            // vẫn chạy trên ảnh full độ phân giải như cũ.
            using Mat fgMask = new Mat();
            if (downscaled) CvInvoke.Resize(fgMaskSmall, fgMask, src.Size, 0, 0, Inter.Linear);
            else fgMaskSmall.CopyTo(fgMask);

            // Làm mềm biên mask để việc ghép nền mới trông tự nhiên hơn, đỡ răng cưa
            using Mat softMask = new Mat();
            CvInvoke.GaussianBlur(fgMask, softMask, new Size(9, 9), 0);

            using Mat alpha3 = new Mat();
            CvInvoke.CvtColor(softMask, alpha3, ColorConversion.Gray2Bgr);
            using Mat alphaF = new Mat();
            alpha3.ConvertTo(alphaF, DepthType.Cv32F, 1.0 / 255.0);

            using Mat srcF = new Mat();
            src.ConvertTo(srcF, DepthType.Cv32F);

            using Mat bgMat = new Mat(src.Size, DepthType.Cv8U, 3);
            bgMat.SetTo(new MCvScalar(bgColor.B, bgColor.G, bgColor.R));
            using Mat bgF = new Mat();
            bgMat.ConvertTo(bgF, DepthType.Cv32F);

            using Mat ones = new Mat(alphaF.Size, DepthType.Cv32F, 3);
            ones.SetTo(new MCvScalar(1, 1, 1));
            using Mat invAlpha = new Mat();
            CvInvoke.Subtract(ones, alphaF, invAlpha);

            using Mat fgPart = new Mat();
            CvInvoke.Multiply(srcF, alphaF, fgPart);
            using Mat bgPart = new Mat();
            CvInvoke.Multiply(bgF, invAlpha, bgPart);

            using Mat blendedF = new Mat();
            CvInvoke.Add(fgPart, bgPart, blendedF);

            using Mat blended8u = new Mat();
            blendedF.ConvertTo(blended8u, DepthType.Cv8U);

            return MatToBitmap(blended8u);
        }

        private static Mat BitmapToMat(Bitmap bmp)
        {
            using var ms = new MemoryStream();
            bmp.Save(ms, System.Drawing.Imaging.ImageFormat.Bmp);
            Mat mat = new Mat();
            CvInvoke.Imdecode(ms.ToArray(), ImreadModes.Color, mat);
            return mat;
        }

        private static Bitmap MatToBitmap(Mat mat)
        {
            using VectorOfByte vb = new VectorOfByte();
            CvInvoke.Imencode(".bmp", mat, vb);
            using var ms = new MemoryStream(vb.ToArray());
            using var temp = new Bitmap(ms);
            return new Bitmap(temp);
        }
    }
}
