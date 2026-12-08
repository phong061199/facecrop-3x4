using System.Drawing.Imaging;
using System.Runtime.InteropServices;
using Emgu.CV;
using Emgu.CV.CvEnum;
using Emgu.CV.Structure;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace FaceCrop3x4
{
    public enum BgModelProfile
    {
        Auto,
        ModNet,
        Rmbg14,
        BiRefNet
    }

    public enum EdgeSide
    {
        Left,
        Right,
        Bottom
    }

    /// <summary>
    /// Tách nền chân dung chất lượng cao dùng ONNX Runtime + Edge-Aware Guided Filter
    /// + Khử viền màu (Foreground Color Decontamination) cho biên tóc/vai mượt mà như Photoshop / Win 11 Photos.
    /// </summary>
    public static class BackgroundRemover
    {
        private static InferenceSession? _session;
        private static string _inputName = "input";
        private static int _fixedInputH = -1;
        private static int _fixedInputW = -1;
        private static BgModelProfile _profile = BgModelProfile.Auto;
        private static readonly object _sessionLock = new();

        public static bool IsLoaded => _session != null;
        public static string? LoadedModelPath { get; private set; }

        public static readonly string[] CandidateModelNames =
        {
            "rmbg-1.4.onnx",
            "bg_model.onnx",
            "rmbg14.onnx",
            "modnet.onnx",
            "birefnet.onnx"
        };

        public static bool LoadModel(string baseDir, BgModelProfile profile = BgModelProfile.Auto)
        {
            foreach (string name in CandidateModelNames)
            {
                string path = Path.Combine(baseDir, name);
                if (File.Exists(path) && LoadModelFile(path, profile))
                    return true;
            }
            return false;
        }

        public static bool LoadModelFile(string modelPath, BgModelProfile profile = BgModelProfile.Auto)
        {
            if (!File.Exists(modelPath)) return false;

            lock (_sessionLock)
            {
                try
                {
                    _session?.Dispose();
                    _session = null;

                    using var opts = new SessionOptions
                    {
                        GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
                        IntraOpNumThreads = Math.Max(1, Math.Min(8, Environment.ProcessorCount)),
                        InterOpNumThreads = 1
                    };

                    var session = new InferenceSession(modelPath, opts);
                    var inMeta = session.InputMetadata.First();
                    _inputName = inMeta.Key;
                    int[] dims = inMeta.Value.Dimensions;

                    _fixedInputH = dims.Length >= 4 && dims[2] > 0 ? dims[2] : -1;
                    _fixedInputW = dims.Length >= 4 && dims[3] > 0 ? dims[3] : -1;

                    if (profile == BgModelProfile.Auto)
                    {
                        string fn = Path.GetFileName(modelPath).ToLowerInvariant();
                        if (fn.Contains("modnet"))
                            _profile = BgModelProfile.ModNet;
                        else if (fn.Contains("biref"))
                            _profile = BgModelProfile.BiRefNet;
                        else if (fn.Contains("rmbg"))
                            _profile = BgModelProfile.Rmbg14;
                        else if ((_fixedInputH == 1024 && _fixedInputW == 1024) || session.OutputMetadata.Count >= 6)
                            _profile = BgModelProfile.Rmbg14;
                        else
                            _profile = BgModelProfile.ModNet;
                    }
                    else
                    {
                        _profile = profile;
                    }

                    _session = session;
                    LoadedModelPath = modelPath;
                    return true;
                }
                catch
                {
                    _session?.Dispose();
                    _session = null;
                    LoadedModelPath = null;
                    return false;
                }
            }
        }

        /// <summary>
        /// Tính mặt nạ alpha [0..1] (1 kênh Cv32F cùng kích thước với <paramref name="srcBgr"/>).
        /// </summary>
        public static Mat? PredictAlphaMask(Mat srcBgr)
        {
            if (_session == null || srcBgr.IsEmpty) return null;

            int srcW = srcBgr.Width;
            int srcH = srcBgr.Height;
            (int inW, int inH) = ChooseModelInputSize(srcW, srcH);

            using Mat resized = new Mat();
            Inter interp = (inW < srcW || inH < srcH) ? Inter.Area : Inter.Linear;
            CvInvoke.Resize(srcBgr, resized, new Size(inW, inH), 0, 0, interp);

            // Đọc toàn bộ byte BGR một lần để điền tensor nhanh (tránh P/Invoke từng pixel)
            int pixelCount = inW * inH;
            byte[] bgrBytes = CopyToByteArray(resized, pixelCount * 3);

            var inputTensor = new DenseTensor<float>(new[] { 1, 3, inH, inW });
            Span<float> dst = inputTensor.Buffer.Span;

            GetNormalizationParams(out float meanR, out float meanG, out float meanB,
                                   out float invStdR, out float invStdG, out float invStdB);

            const float inv255 = 1.0f / 255.0f;
            int gOffset = pixelCount;
            int bOffset = pixelCount * 2;
            for (int i = 0; i < pixelCount; i++)
            {
                int p = i * 3;
                float b = bgrBytes[p] * inv255;
                float g = bgrBytes[p + 1] * inv255;
                float r = bgrBytes[p + 2] * inv255;

                dst[i] = (r - meanR) * invStdR;
                dst[gOffset + i] = (g - meanG) * invStdG;
                dst[bOffset + i] = (b - meanB) * invStdB;
            }

            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor(_inputName, inputTensor)
            };

            float[] outData;
            int outH, outW;
            lock (_sessionLock)
            {
                if (_session == null) return null;
                using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results = _session.Run(inputs);
                // BiRefNet xuất nhiều stage nên lấy đầu ra cuối; RMBG-1.4 / MODNet lấy đầu ra đầu tiên
                var chosen = _profile == BgModelProfile.BiRefNet ? results.Last() : results.First();
                var outTensor = chosen.AsTensor<float>();
                int[] outDims = outTensor.Dimensions.ToArray();
                outH = outDims[^2];
                outW = outDims[^1];
                outData = outTensor.ToArray();
            }

            // Chuẩn hóa dải giá trị output về [0..1]
            NormalizeModelOutput(outData);

            using Mat rawMask = new Mat(outH, outW, DepthType.Cv32F, 1);
            Marshal.Copy(outData, 0, rawMask.DataPointer, outH * outW);

            // Phóng to mask về đúng kích thước ảnh crop và kẹp chặt [0..1] (tránh overshoot của Cubic)
            using Mat upscaled = new Mat();
            CvInvoke.Resize(rawMask, upscaled, new Size(srcW, srcH), 0, 0, Inter.Cubic);
            Clamp01(upscaled);

            // Tinh chỉnh biên theo cạnh thật của ảnh gốc bằng Guided Filter trong dải biên
            Mat refined = RefineMaskEdges(srcBgr, upscaled);
            return refined;
        }

        /// <summary>
        /// Ghép ảnh chân dung (<paramref name="fgBgr"/>) lên nền màu <paramref name="bgColor"/>
        /// bằng mặt nạ alpha [0..1] (<paramref name="alphaMask"/>), kèm khử viền màu cũ (decontamination).
        /// </summary>
        public static Bitmap CompositeWithDecontamination(Mat fgBgr, Mat alphaMask, Color bgColor)
        {
            using Mat blended8u = CompositeMatWithDecontamination(fgBgr, alphaMask, bgColor);
            return MatToBitmap(blended8u);
        }

        /// <summary>
        /// Phiên bản trả về Mat BGR 8-bit sau khi khử viền màu và ghép nền.
        /// </summary>
        public static Mat CompositeMatWithDecontamination(Mat fgBgr, Mat alphaMask, Color bgColor)
        {
            using Mat srcF = new Mat();
            fgBgr.ConvertTo(srcF, DepthType.Cv32F, 1.0 / 255.0);

            // 1. Khử viền màu nền cũ trên dải bán trong suốt (0 < alpha < 0.96)
            using Mat cleanFg = DecontaminateForeground(srcF, alphaMask);

            // 2. Pha trộn alpha lên màu nền đích
            using Mat alpha3 = new Mat();
            CvInvoke.CvtColor(alphaMask, alpha3, ColorConversion.Gray2Bgr);

            using Mat ones = new Mat(alpha3.Size, DepthType.Cv32F, 3);
            ones.SetTo(new MCvScalar(1.0, 1.0, 1.0));
            using Mat invAlpha = new Mat();
            CvInvoke.Subtract(ones, alpha3, invAlpha);

            using Mat bgF = new Mat(srcF.Size, DepthType.Cv32F, 3);
            bgF.SetTo(new MCvScalar(bgColor.B / 255.0, bgColor.G / 255.0, bgColor.R / 255.0));

            using Mat fgPart = new Mat();
            CvInvoke.Multiply(cleanFg, alpha3, fgPart);
            using Mat bgPart = new Mat();
            CvInvoke.Multiply(bgF, invAlpha, bgPart);

            using Mat blendedF = new Mat();
            CvInvoke.Add(fgPart, bgPart, blendedF);

            Mat blended8u = new Mat();
            blendedF.ConvertTo(blended8u, DepthType.Cv8U, 255.0);
            return blended8u;
        }

        /// <summary>
        /// Kiểm tra xem chủ thể (alpha &gt; 0.35) có chạm sát mép ảnh ở cạnh chỉ định hay không.
        /// </summary>
        public static bool EdgeHasForeground(Mat alphaMask, EdgeSide side)
        {
            if (alphaMask.IsEmpty) return false;
            int w = alphaMask.Width;
            int h = alphaMask.Height;
            float[] data = CopyToFloatArray(alphaMask, w * h);

            int fgCount = 0;
            int len = 0;
            switch (side)
            {
                case EdgeSide.Left:
                    len = h;
                    for (int y = 0; y < h; y++)
                        if (data[y * w] > 0.35f) fgCount++;
                    break;
                case EdgeSide.Right:
                    len = h;
                    for (int y = 0; y < h; y++)
                        if (data[y * w + (w - 1)] > 0.35f) fgCount++;
                    break;
                case EdgeSide.Bottom:
                    len = w;
                    int rowOffset = (h - 1) * w;
                    for (int x = 0; x < w; x++)
                        if (data[rowOffset + x] > 0.35f) fgCount++;
                    break;
            }

            return len > 0 && fgCount >= Math.Max(3, (int)(len * 0.04));
        }

        /// <summary>
        /// Mở rộng viền sau khi đã tách nền: phần trên (padTop) luôn điền màu nền chuẩn;
        /// phần trái/phải/dưới nếu còn dư sẽ kéo giãn nhẹ kèm làm mờ tăng dần theo khoảng cách
        /// để tránh sọc kẻ dọc/ngang cứng (barcode artifact).
        /// </summary>
        public static Mat PadCompositedBorder(Mat innerBgr, int padTop, int padBottom, int padLeft, int padRight, Color bgColor)
        {
            if (padTop == 0 && padBottom == 0 && padLeft == 0 && padRight == 0)
                return innerBgr.Clone();

            int innerW = innerBgr.Width;
            int innerH = innerBgr.Height;

            // Bước 1: kéo giãn trái/phải/dưới từ ảnh đã ghép nền (vùng nền ở biên đã là màu thuần bgColor)
            using Mat sideBottomPadded = new Mat();
            if (padLeft > 0 || padRight > 0 || padBottom > 0)
                CvInvoke.CopyMakeBorder(innerBgr, sideBottomPadded, 0, padBottom, padLeft, padRight, BorderType.Replicate);
            else
                innerBgr.CopyTo(sideBottomPadded);

            // Bước 2: làm mềm dần phần pixel mở rộng (không chạm vào vùng ảnh thật bên trong)
            if (padLeft > 0 || padRight > 0 || padBottom > 0)
            {
                using Mat blurred = new Mat();
                CvInvoke.GaussianBlur(sideBottomPadded, blurred, new Size(0, 0), 12.0, 12.0, BorderType.Reflect);

                int pw = sideBottomPadded.Width;
                int ph = sideBottomPadded.Height;
                int totalBytes = pw * ph * 3;
                byte[] origBytes = CopyToByteArray(sideBottomPadded, totalBytes);
                byte[] blurBytes = CopyToByteArray(blurred, totalBytes);

                const float fadeDist = 18.0f;
                for (int y = 0; y < ph; y++)
                {
                    int dy = y >= innerH ? (y - innerH + 1) : 0;
                    for (int x = 0; x < pw; x++)
                    {
                        int dx = 0;
                        if (x < padLeft) dx = padLeft - x;
                        else if (x >= padLeft + innerW) dx = x - (padLeft + innerW) + 1;

                        int dist = Math.Max(dx, dy);
                        if (dist <= 0) continue;

                        float t = Math.Min(1.0f, dist / fadeDist);
                        int p = (y * pw + x) * 3;
                        origBytes[p] = (byte)Math.Round(origBytes[p] * (1.0f - t) + blurBytes[p] * t);
                        origBytes[p + 1] = (byte)Math.Round(origBytes[p + 1] * (1.0f - t) + blurBytes[p + 1] * t);
                        origBytes[p + 2] = (byte)Math.Round(origBytes[p + 2] * (1.0f - t) + blurBytes[p + 2] * t);
                    }
                }

                using Mat smoothed = new Mat(ph, pw, DepthType.Cv8U, 3);
                Marshal.Copy(origBytes, 0, smoothed.DataPointer, totalBytes);

                if (padTop > 0)
                {
                    Mat finalMat = new Mat();
                    CvInvoke.CopyMakeBorder(smoothed, finalMat, padTop, 0, 0, 0, BorderType.Constant,
                        new MCvScalar(bgColor.B, bgColor.G, bgColor.R));
                    return finalMat;
                }
                return smoothed.Clone();
            }

            // Chỉ có padTop: điền thuần màu nền đích
            Mat topOnly = new Mat();
            CvInvoke.CopyMakeBorder(sideBottomPadded, topOnly, padTop, 0, 0, 0, BorderType.Constant,
                new MCvScalar(bgColor.B, bgColor.G, bgColor.R));
            return topOnly;
        }

        private static (int w, int h) ChooseModelInputSize(int srcW, int srcH)
        {
            if (_fixedInputW > 0 && _fixedInputH > 0)
                return (_fixedInputW, _fixedInputH);

            if (_profile == BgModelProfile.Rmbg14 || _profile == BgModelProfile.BiRefNet)
                return (1024, 1024);

            // MODNet / model động: giữ đúng tỉ lệ khung, cạnh ngắn ~512, bội số của 32
            double scale = 512.0 / Math.Min(srcW, srcH);
            int w = (int)Math.Round(srcW * scale / 32.0) * 32;
            int h = (int)Math.Round(srcH * scale / 32.0) * 32;
            w = Math.Clamp(w, 256, 768);
            h = Math.Clamp(h, 256, 768);
            return (w, h);
        }

        private static void GetNormalizationParams(
            out float meanR, out float meanG, out float meanB,
            out float invStdR, out float invStdG, out float invStdB)
        {
            switch (_profile)
            {
                case BgModelProfile.Rmbg14:
                    meanR = meanG = meanB = 0.5f;
                    invStdR = invStdG = invStdB = 1.0f;
                    break;
                case BgModelProfile.BiRefNet:
                    meanR = 0.485f; meanG = 0.456f; meanB = 0.406f;
                    invStdR = 1.0f / 0.229f; invStdG = 1.0f / 0.224f; invStdB = 1.0f / 0.225f;
                    break;
                default: // MODNet
                    meanR = meanG = meanB = 0.5f;
                    invStdR = invStdG = invStdB = 2.0f;
                    break;
            }
        }

        private static void NormalizeModelOutput(float[] data)
        {
            if (_profile == BgModelProfile.BiRefNet)
            {
                for (int i = 0; i < data.Length; i++)
                    data[i] = 1.0f / (1.0f + MathF.Exp(-data[i]));
                return;
            }

            if (_profile == BgModelProfile.Rmbg14)
            {
                float min = float.MaxValue, max = float.MinValue;
                for (int i = 0; i < data.Length; i++)
                {
                    if (data[i] < min) min = data[i];
                    if (data[i] > max) max = data[i];
                }
                float range = max - min;
                if (range > 1e-5f)
                {
                    float inv = 1.0f / range;
                    for (int i = 0; i < data.Length; i++)
                        data[i] = Math.Clamp((data[i] - min) * inv, 0f, 1f);
                    return;
                }
            }

            for (int i = 0; i < data.Length; i++)
                data[i] = Math.Clamp(data[i], 0f, 1f);
        }

        /// <summary>
        /// Guided Filter trên vùng biên (0 &lt; alpha &lt; 1) để bám chính xác vào sợi tóc/viền áo độ phân giải cao,
        /// đồng thời giữ nguyên vùng lõi chủ thể (alpha=1) và vùng nền chắc chắn (alpha=0).
        /// </summary>
        private static Mat RefineMaskEdges(Mat srcBgr, Mat rawAlpha)
        {
            // Tính ảnh dẫn hướng grayscale [0..1]
            using Mat gray = new Mat();
            CvInvoke.CvtColor(srcBgr, gray, ColorConversion.Bgr2Gray);
            using Mat guide = new Mat();
            gray.ConvertTo(guide, DepthType.Cv32F, 1.0 / 255.0);

            // Bán kính tỉ lệ nhẹ theo kích thước ảnh (4..8px)
            int minDim = Math.Min(srcBgr.Width, srcBgr.Height);
            int radius = Math.Clamp((int)Math.Round(minDim * 0.005), 3, 8);
            int ksize = radius * 2 + 1;
            var kSize = new Size(ksize, ksize);
            const double eps = 0.0015;

            using Mat meanI = new Mat();
            using Mat meanP = new Mat();
            CvInvoke.BoxFilter(guide, meanI, DepthType.Cv32F, kSize, new Point(-1, -1), true, BorderType.Reflect);
            CvInvoke.BoxFilter(rawAlpha, meanP, DepthType.Cv32F, kSize, new Point(-1, -1), true, BorderType.Reflect);

            using Mat corrIp = new Mat();
            using Mat ip = new Mat();
            CvInvoke.Multiply(guide, rawAlpha, ip);
            CvInvoke.BoxFilter(ip, corrIp, DepthType.Cv32F, kSize, new Point(-1, -1), true, BorderType.Reflect);

            using Mat meanImulP = new Mat();
            CvInvoke.Multiply(meanI, meanP, meanImulP);
            using Mat covIp = new Mat();
            CvInvoke.Subtract(corrIp, meanImulP, covIp);

            using Mat ii = new Mat();
            using Mat corrII = new Mat();
            CvInvoke.Multiply(guide, guide, ii);
            CvInvoke.BoxFilter(ii, corrII, DepthType.Cv32F, kSize, new Point(-1, -1), true, BorderType.Reflect);

            using Mat meanI2 = new Mat();
            CvInvoke.Multiply(meanI, meanI, meanI2);
            using Mat varI = new Mat();
            CvInvoke.Subtract(corrII, meanI2, varI);

            using Mat epsMat = new Mat(varI.Size, DepthType.Cv32F, 1);
            epsMat.SetTo(new MCvScalar(eps));
            using Mat denom = new Mat();
            CvInvoke.Add(varI, epsMat, denom);

            using Mat a = new Mat();
            CvInvoke.Divide(covIp, denom, a);

            using Mat aMeanI = new Mat();
            CvInvoke.Multiply(a, meanI, aMeanI);
            using Mat b = new Mat();
            CvInvoke.Subtract(meanP, aMeanI, b);

            using Mat meanA = new Mat();
            using Mat meanB = new Mat();
            CvInvoke.BoxFilter(a, meanA, DepthType.Cv32F, kSize, new Point(-1, -1), true, BorderType.Reflect);
            CvInvoke.BoxFilter(b, meanB, DepthType.Cv32F, kSize, new Point(-1, -1), true, BorderType.Reflect);

            using Mat q1 = new Mat();
            CvInvoke.Multiply(meanA, guide, q1);
            using Mat guided = new Mat();
            CvInvoke.Add(q1, meanB, guided);
            Clamp01(guided);

            // Chỉ trộn guided filter mạnh tại dải biên (4 * alpha * (1 - alpha)), giữ sạch ruột và nền
            Mat result = new Mat(rawAlpha.Size, DepthType.Cv32F, 1);
            int total = rawAlpha.Width * rawAlpha.Height;
            float[] rawArr = CopyToFloatArray(rawAlpha, total);
            float[] guiArr = CopyToFloatArray(guided, total);

            for (int i = 0; i < total; i++)
            {
                float r = rawArr[i];
                float edgeW = 4.0f * r * (1.0f - r); // 0 tại r=0,1; 1 tại r=0.5
                float v = r + edgeW * 0.70f * (guiArr[i] - r);
                // Loại bỏ sương mờ cực nhỏ ở nền (<0.015) và lỗ kim cực nhỏ ở ruột (>0.99)
                if (v < 0.015f) v = 0f;
                else if (v > 0.99f) v = 1f;
                rawArr[i] = v;
            }

            Marshal.Copy(rawArr, 0, result.DataPointer, total);
            return result;
        }

        /// <summary>
        /// Ước lượng màu chủ thể thuần (loại bỏ màu nền cũ bị trộn vào viền tóc/áo)
        /// bằng lan truyền trọng số đa tỉ lệ từ các pixel chủ thể chắc chắn (alpha cao).
        /// </summary>
        private static Mat DecontaminateForeground(Mat srcF, Mat alphaMask)
        {
            int total = alphaMask.Width * alphaMask.Height;
            float[] alphaArr = CopyToFloatArray(alphaMask, total);

            // Trọng số tin cậy chủ thể = alpha^4 (ưu tiên rất mạnh pixel đặc ruột)
            float[] wArr = new float[total];
            for (int i = 0; i < total; i++)
            {
                float a = alphaArr[i];
                float a2 = a * a;
                wArr[i] = a2 * a2;
            }

            using Mat w1 = new Mat(alphaMask.Size, DepthType.Cv32F, 1);
            Marshal.Copy(wArr, 0, w1.DataPointer, total);
            using Mat w3 = new Mat();
            CvInvoke.CvtColor(w1, w3, ColorConversion.Gray2Bgr);

            using Mat weightedFg = new Mat();
            CvInvoke.Multiply(srcF, w3, weightedFg);

            int minDim = Math.Min(srcF.Width, srcF.Height);
            double sigmaFine = Math.Clamp(minDim * 0.004, 2.0, 5.0);
            double sigmaCoarse = Math.Clamp(minDim * 0.016, 6.0, 18.0);

            using Mat fgFine = new Mat();
            using Mat wFine = new Mat();
            CvInvoke.GaussianBlur(weightedFg, fgFine, new Size(0, 0), sigmaFine, sigmaFine, BorderType.Reflect);
            CvInvoke.GaussianBlur(w3, wFine, new Size(0, 0), sigmaFine, sigmaFine, BorderType.Reflect);

            using Mat fgCoarse = new Mat();
            using Mat wCoarse = new Mat();
            CvInvoke.GaussianBlur(weightedFg, fgCoarse, new Size(0, 0), sigmaCoarse, sigmaCoarse, BorderType.Reflect);
            CvInvoke.GaussianBlur(w3, wCoarse, new Size(0, 0), sigmaCoarse, sigmaCoarse, BorderType.Reflect);

            // F_est = (fgFine + 0.05 * fgCoarse) / (wFine + 0.05 * wCoarse + 1e-5)
            using Mat fgMix = new Mat();
            using Mat wMix = new Mat();
            CvInvoke.AddWeighted(fgFine, 1.0, fgCoarse, 0.05, 0.0, fgMix);
            CvInvoke.AddWeighted(wFine, 1.0, wCoarse, 0.05, 1e-5, wMix);

            using Mat estFg = new Mat();
            CvInvoke.Divide(fgMix, wMix, estFg);

            // Trộn màu gốc và F_est: vùng ruột (alpha >= 0.96) giữ 100% ảnh gốc sắc nét,
            // vùng viền bán trong suốt thay thế dần bằng F_est để triệt tiêu halo màu nền cũ.
            float[] srcArr = CopyToFloatArray(srcF, total * 3);
            float[] estArr = CopyToFloatArray(estFg, total * 3);

            for (int i = 0; i < total; i++)
            {
                float a = alphaArr[i];
                if (a >= 0.96f) continue;

                // Khi a tiến về 0 -> giữ F_est gần 100%; khi a gần 0.96 -> giữ ảnh gốc
                float t = a / 0.96f;
                float keepOrig = t * t;
                float useEst = 1.0f - keepOrig;

                int p = i * 3;
                srcArr[p] = Math.Clamp(srcArr[p] * keepOrig + estArr[p] * useEst, 0f, 1f);
                srcArr[p + 1] = Math.Clamp(srcArr[p + 1] * keepOrig + estArr[p + 1] * useEst, 0f, 1f);
                srcArr[p + 2] = Math.Clamp(srcArr[p + 2] * keepOrig + estArr[p + 2] * useEst, 0f, 1f);
            }

            Mat result = new Mat(srcF.Size, DepthType.Cv32F, 3);
            Marshal.Copy(srcArr, 0, result.DataPointer, srcArr.Length);
            return result;
        }

        private static byte[] CopyToByteArray(Mat mat, int length)
        {
            byte[] arr = new byte[length];
            if (mat.IsContinuous)
            {
                Marshal.Copy(mat.DataPointer, arr, 0, length);
            }
            else
            {
                using Mat cont = mat.Clone();
                Marshal.Copy(cont.DataPointer, arr, 0, length);
            }
            return arr;
        }

        private static float[] CopyToFloatArray(Mat mat, int length)
        {
            float[] arr = new float[length];
            if (mat.IsContinuous)
            {
                Marshal.Copy(mat.DataPointer, arr, 0, length);
            }
            else
            {
                using Mat cont = mat.Clone();
                Marshal.Copy(cont.DataPointer, arr, 0, length);
            }
            return arr;
        }

        private static void Clamp01(Mat mat)
        {
            CvInvoke.Max(mat, new ScalarArray(0.0), mat);
            CvInvoke.Min(mat, new ScalarArray(1.0), mat);
        }

        private static Bitmap MatToBitmap(Mat mat)
        {
            using var vb = new Emgu.CV.Util.VectorOfByte();
            CvInvoke.Imencode(".bmp", mat, vb);
            using var ms = new MemoryStream(vb.ToArray());
            using var temp = new Bitmap(ms);
            return new Bitmap(temp);
        }
    }
}
