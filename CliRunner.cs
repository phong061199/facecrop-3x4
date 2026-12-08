using Emgu.CV;
using Emgu.CV.Dnn;

namespace FaceCrop3x4
{
    /// <summary>
    /// Chạy chế độ dòng lệnh (không mở giao diện), dùng để tích hợp với n8n, Windows Task Scheduler,
    /// hoặc bất kỳ script/automation nào khác.
    ///
    /// Ví dụ:
    ///   FaceCrop3x4.exe --input "C:\anh_can_cat" --output "C:\ket_qua" --removebg --bgcolor white
    ///   FaceCrop3x4.exe --watch "C:\thu_muc_theo_doi" --move-processed
    /// </summary>
    internal static class CliRunner
    {
        public static int Run(string[] args)
        {
            var map = ParseArgs(args);
            string baseDir = AppContext.BaseDirectory;

            Console.WriteLine("Dang nap model nhan dien khuon mat...");
            var net = PhotoProcessor.LoadFaceNet(baseDir);
            var cascade = PhotoProcessor.LoadCascade(baseDir);
            PhotoProcessor.LoadBgModel(baseDir);
            if (!PhotoProcessor.HasBgModel)
            {
                Console.WriteLine("[CANH BAO] Khong tim thay model AI tach nen (rmbg-1.4.onnx / bg_model.onnx), se dung GrabCut du phong.");
            }
            if (net == null && cascade == null)
            {
                Console.WriteLine("[LOI] Khong tim thay model nhan dien khuon mat. Kiem tra file deploy.prototxt / " +
                    "res10_300x300_ssd_iter_140000.caffemodel / haarcascade_frontalface_default.xml cung thu muc voi file exe.");
                return 1;
            }

            var opt = BuildOptions(map);

            if (map.TryGetValue("watch", out var watchDir))
            {
                return RunWatch(watchDir, map, net, cascade, opt);
            }

            if (!map.TryGetValue("input", out var input))
            {
                Console.WriteLine("[LOI] Thieu --input <file_hoac_thu_muc>. Dung --help de xem huong dan.");
                return 1;
            }

            var files = new List<string>();
            if (Directory.Exists(input))
                files.AddRange(Directory.GetFiles(input)
                    .Where(f => PhotoProcessor.ImageExtensions.Contains(Path.GetExtension(f).ToLower())));
            else if (File.Exists(input))
                files.Add(input);
            else
            {
                Console.WriteLine($"[LOI] Khong tim thay: {input}");
                return 1;
            }

            if (files.Count == 0)
            {
                Console.WriteLine("[LOI] Khong co anh hop le (jpg/png/bmp) de xu ly.");
                return 1;
            }

            string? outputDirOpt = map.TryGetValue("output", out var o) ? o : null;
            int ok = 0;
            foreach (var f in files)
            {
                string outDir = outputDirOpt ?? Path.Combine(Path.GetDirectoryName(Path.GetFullPath(f))!, "AnhThe3x4");
                var (success, message, outPath) = PhotoProcessor.ProcessFile(f, outDir, net, cascade, opt);
                if (success) { ok++; Console.WriteLine($"[OK] {Path.GetFileName(f)} -> {outPath}"); }
                else Console.WriteLine($"[LOI] {Path.GetFileName(f)}: {message}");
            }

            Console.WriteLine($"--- Hoan tat: {ok}/{files.Count} anh thanh cong ---");
            return ok == files.Count ? 0 : 2;
        }

        private static int RunWatch(string watchDir, Dictionary<string, string> map,
            Net? net, CascadeClassifier? cascade, ProcessingOptions opt)
        {
            if (!Directory.Exists(watchDir))
            {
                Console.WriteLine($"[LOI] Thu muc theo doi khong ton tai: {watchDir}");
                return 1;
            }

            string outputDir = map.TryGetValue("output", out var o) ? o : Path.Combine(watchDir, "AnhThe3x4");
            bool moveProcessed = map.ContainsKey("move-processed");
            string doneDir = Path.Combine(watchDir, "DaXuLy");

            Console.WriteLine($"Dang theo doi thu muc: {watchDir}");
            Console.WriteLine($"Ket qua luu vao: {outputDir}");
            Console.WriteLine("Nhan Ctrl+C de dung.");

            var pending = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            object lockObj = new();

            void HandleFile(string path)
            {
                if (!PhotoProcessor.ImageExtensions.Contains(Path.GetExtension(path).ToLower())) return;
                lock (lockObj)
                {
                    if (pending.Contains(path)) return;
                    pending.Add(path);
                }
                Task.Run(() =>
                {
                    try
                    {
                        WaitForFileReady(path);
                        if (!File.Exists(path)) return; // file co the da bi xoa trong luc cho
                        var (success, message, outPath) = PhotoProcessor.ProcessFile(path, outputDir, net, cascade, opt);
                        if (success)
                        {
                            Console.WriteLine($"[OK] {Path.GetFileName(path)} -> {outPath}");
                            if (moveProcessed)
                            {
                                try
                                {
                                    Directory.CreateDirectory(doneDir);
                                    string dest = Path.Combine(doneDir, Path.GetFileName(path));
                                    File.Move(path, dest, true);
                                }
                                catch { /* bo qua neu khong di chuyen duoc */ }
                            }
                        }
                        else
                        {
                            Console.WriteLine($"[LOI] {Path.GetFileName(path)}: {message}");
                        }
                    }
                    finally
                    {
                        lock (lockObj) { pending.Remove(path); }
                    }
                });
            }

            using var watcher = new FileSystemWatcher(watchDir)
            {
                IncludeSubdirectories = false,
                NotifyFilter = NotifyFilters.FileName | NotifyFilters.LastWrite
            };
            watcher.Created += (s, e) => HandleFile(e.FullPath);
            watcher.Renamed += (s, e) => HandleFile(e.FullPath);
            watcher.EnableRaisingEvents = true;

            // Xu ly luon cac file da co san trong thu muc tu truoc khi bat dau theo doi
            foreach (var f in Directory.GetFiles(watchDir)
                .Where(f => PhotoProcessor.ImageExtensions.Contains(Path.GetExtension(f).ToLower())))
                HandleFile(f);

            var exitEvent = new ManualResetEvent(false);
            Console.CancelKeyPress += (s, e) => { e.Cancel = true; exitEvent.Set(); };
            exitEvent.WaitOne();
            Console.WriteLine("Da dung theo doi.");
            return 0;
        }

        // Doi cho den khi file ghi xong hoan toan (kich thuoc on dinh + mo doc duoc doc quyen),
        // tranh xu ly file dang duoc copy/tai xuong do dang.
        private static void WaitForFileReady(string path, int maxWaitMs = 15000)
        {
            long lastSize = -1;
            int waited = 0;
            while (waited < maxWaitMs)
            {
                try
                {
                    if (!File.Exists(path)) return;
                    long size = new FileInfo(path).Length;
                    if (size == lastSize && size > 0)
                    {
                        using var fs = File.Open(path, FileMode.Open, FileAccess.Read, FileShare.None);
                        return; // mo doc-doc duoc nghia la file da ghi xong, khong con tien trinh nao khac giu
                    }
                    lastSize = size;
                }
                catch
                {
                    // file dang bi khoa boi tien trinh khac (dang copy/ghi), thu lai sau
                }
                Thread.Sleep(400);
                waited += 400;
            }
        }

        private static ProcessingOptions BuildOptions(Dictionary<string, string> map)
        {
            var opt = new ProcessingOptions();
            if (map.TryGetValue("width", out var w) && int.TryParse(w, out var wi)) opt.OutputWidth = wi;
            if (map.TryGetValue("height", out var h) && int.TryParse(h, out var hi)) opt.OutputHeight = hi;
            if (map.TryGetValue("head-ratio", out var hr) && double.TryParse(hr, out var hrv)) opt.HeadRatio = hrv / 100.0;
            if (map.TryGetValue("vertical-pos", out var vp) && double.TryParse(vp, out var vpv)) opt.VerticalPos = vpv / 100.0;
            if (map.TryGetValue("brightness", out var br) && int.TryParse(br, out var bri)) opt.Brightness = bri;
            if (map.TryGetValue("smooth", out var sm) && double.TryParse(sm, out var smv)) opt.SmoothStrength = smv / 100.0;
            if (map.TryGetValue("blemish", out var bl) && double.TryParse(bl, out var blv)) opt.BlemishStrength = blv / 100.0;
            opt.RemoveBackground = map.ContainsKey("removebg");
            if (map.TryGetValue("bgcolor", out var bg)) opt.BackgroundColor = ProcessingOptions.ParseBgColorName(bg);
            opt.StripLeadingNumber = !map.ContainsKey("keep-number"); // mac dinh bo so dau ten file, dung --keep-number de tat
            return opt;
        }

        private static Dictionary<string, string> ParseArgs(string[] args)
        {
            var map = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            for (int i = 0; i < args.Length; i++)
            {
                if (!args[i].StartsWith("--")) continue;
                string key = args[i].TrimStart('-');
                string value = "";
                if (i + 1 < args.Length && !args[i + 1].StartsWith("--"))
                {
                    value = args[i + 1];
                    i++;
                }
                map[key] = value;
            }
            return map;
        }

        public static void PrintHelp()
        {
            Console.WriteLine("FaceCrop3x4 - phan mem cat anh the tu dong (che do dong lenh)");
            Console.WriteLine();
            Console.WriteLine("Xu ly 1 lan:");
            Console.WriteLine("  FaceCrop3x4.exe --input <file_hoac_thu_muc> [tuy chon...]");
            Console.WriteLine();
            Console.WriteLine("Theo doi thu muc lien tuc (dung cho n8n / chay nen):");
            Console.WriteLine("  FaceCrop3x4.exe --watch <thu_muc> [--move-processed] [tuy chon...]");
            Console.WriteLine();
            Console.WriteLine("Tuy chon chung:");
            Console.WriteLine("  --output <thu_muc>          Thu muc luu ket qua (mac dinh: <input>/AnhThe3x4)");
            Console.WriteLine("  --width <so>                 Chieu rong px (mac dinh 2442)");
            Console.WriteLine("  --height <so>                 Chieu cao px (mac dinh 3256)");
            Console.WriteLine("  --head-ratio <20-75>         Do rong khung, %% dau chiem khung (mac dinh 42)");
            Console.WriteLine("  --vertical-pos <20-80>       Vi tri mat theo chieu doc %% (mac dinh 50)");
            Console.WriteLine("  --brightness <-100..100>     Do sang (mac dinh 0)");
            Console.WriteLine("  --smooth <0-100>             Lam min da %% (mac dinh 0)");
            Console.WriteLine("  --blemish <0-100>            Ca mun %% (mac dinh 0)");
            Console.WriteLine("  --removebg                   Bat xoa nen");
            Console.WriteLine("  --keep-number                 Giu nguyen so thu tu o dau ten file (mac dinh se tu dong bo,");
            Console.WriteLine("                                 vd \"2425 Vo Anh Thanh\" -> \"Vo Anh Thanh\")");
            Console.WriteLine("  --bgcolor <white|lightblue|darkblue|red|gray>  Mau nen (mac dinh white)");
            Console.WriteLine("  --move-processed              (chi voi --watch) chuyen anh goc da xu ly vao thu muc con DaXuLy");
            Console.WriteLine();
            Console.WriteLine("Vi du goi tu n8n (Execute Command node):");
            Console.WriteLine("  \"C:\\App\\FaceCrop3x4.exe\" --input \"{{$json.folder}}\" --output \"C:\\Ket qua\" --removebg --bgcolor white");
        }
    }
}
