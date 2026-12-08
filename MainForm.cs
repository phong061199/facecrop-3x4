using System.Drawing.Drawing2D;
using Emgu.CV;
using Emgu.CV.Dnn;

namespace FaceCrop3x4
{
    public class MainForm : Form
    {
        private readonly List<string> _selectedPaths = new();
        private string? _outputDir = null;
        private CascadeClassifier? _faceCascade;
        private Net? _faceNet;

        // --- Bảng màu theo theme ---
        private sealed class ThemePalette
        {
            public string Name = "";
            public Color FormBack;
            public Color HeaderTop, HeaderBottom;
            public Color GroupBack, GroupText;
            public Color LabelText, HintText;
            public Color InputBack, InputText;
            public Color ListBack, ListText;
            public Color PreviewBack;
            public Color Accent;
            public Color RunButton;
            public Color BorderColor;

            public static readonly ThemePalette Light = new()
            {
                Name = "Sáng",
                FormBack = Color.FromArgb(243, 245, 248),
                HeaderTop = Color.FromArgb(24, 33, 51), HeaderBottom = Color.FromArgb(24, 33, 51),
                GroupBack = Color.White, GroupText = Color.FromArgb(30, 30, 30),
                LabelText = Color.FromArgb(40, 40, 40), HintText = Color.Gray,
                InputBack = Color.White, InputText = Color.Black,
                ListBack = Color.White, ListText = Color.Black,
                PreviewBack = Color.Gainsboro,
                Accent = Color.FromArgb(37, 99, 235),
                RunButton = Color.FromArgb(22, 163, 74),
                BorderColor = Color.FromArgb(210, 214, 220)
            };

            public static readonly ThemePalette Dark = new()
            {
                Name = "Tối",
                FormBack = Color.FromArgb(24, 26, 32),
                HeaderTop = Color.FromArgb(10, 11, 15), HeaderBottom = Color.FromArgb(10, 11, 15),
                GroupBack = Color.FromArgb(34, 37, 46), GroupText = Color.FromArgb(230, 230, 235),
                LabelText = Color.FromArgb(215, 217, 222), HintText = Color.FromArgb(140, 145, 155),
                InputBack = Color.FromArgb(46, 49, 60), InputText = Color.White,
                ListBack = Color.FromArgb(46, 49, 60), ListText = Color.White,
                PreviewBack = Color.FromArgb(52, 55, 66),
                Accent = Color.FromArgb(96, 150, 255),
                RunButton = Color.FromArgb(34, 150, 90),
                BorderColor = Color.FromArgb(70, 74, 88)
            };

            public static readonly ThemePalette Modern = new()
            {
                Name = "Hiện đại",
                FormBack = Color.FromArgb(238, 236, 250),
                HeaderTop = Color.FromArgb(76, 29, 149), HeaderBottom = Color.FromArgb(37, 99, 235),
                GroupBack = Color.White, GroupText = Color.FromArgb(41, 25, 71),
                LabelText = Color.FromArgb(50, 40, 70), HintText = Color.FromArgb(130, 120, 150),
                InputBack = Color.White, InputText = Color.Black,
                ListBack = Color.White, ListText = Color.Black,
                PreviewBack = Color.FromArgb(228, 222, 248),
                Accent = Color.FromArgb(124, 58, 237),
                RunButton = Color.FromArgb(16, 185, 129),
                BorderColor = Color.FromArgb(210, 200, 235)
            };
        }

        private ThemePalette _theme = ThemePalette.Light;

        // --- Controls ---
        private Panel _pnlHeader = new();
        private Label _lblTitle = new();
        private Label _lblAuthor = new();
        private Button _btnThemeLight = new();
        private Button _btnThemeDark = new();
        private Button _btnThemeModern = new();

        private GroupBox _grpSource = new();
        private GroupBox _grpOpt = new();
        private GroupBox _grpAuto = new();

        private Label _lblSelected = new();
        private Label _lblOutDir = new();
        private NumericUpDown _numWidth = new();
        private NumericUpDown _numHeight = new();
        private NumericUpDown _numHeadRatio = new();
        private NumericUpDown _numVerticalPos = new();
        private NumericUpDown _numBrightness = new();
        private NumericUpDown _numSmooth = new();
        private NumericUpDown _numBlemish = new();
        private CheckBox _chkRemoveBg = new();
        private ComboBox _cmbBgColor = new();
        private CheckBox _chkStripNumber = new();
        private CheckBox _chkWatch = new();
        private Label _lblWatchStatus = new();
        private Button _btnRun = new();
        private Button _btnStop = new();
        private Label _lblRunProgress = new();
        private ListBox _lstResults = new();
        private PictureBox _picPreview = new();
        private Label _lblPreviewHint = new();
        private CancellationTokenSource? _processCts;

        private readonly List<Label> _hintLabels = new();
        private readonly List<Label> _normalLabels = new();
        private readonly List<Button> _secondaryButtons = new();
        private readonly List<Button> _primaryButtons = new();

        // --- Trạng thái xem trước trực tiếp ---
        private string? _previewImagePath;
        private Rectangle? _previewFaceBox;
        private bool _previewBusy;
        private readonly System.Windows.Forms.Timer _previewTimer = new() { Interval = 450 };

        // --- Trạng thái theo dõi thư mục (watch-folder) ---
        private string? _watchDir;
        private FileSystemWatcher? _watcher;
        private readonly HashSet<string> _watchPending = new(StringComparer.OrdinalIgnoreCase);
        private readonly object _watchLock = new();
        private NotifyIcon? _trayIcon;
        private bool _forceClose = false;

        private class ResultItem
        {
            public string Display = "";
            public string? OutputPath;
            public override string ToString() => Display;
        }

        public MainForm()
        {
            Text = "Phần mềm cắt ảnh thẻ tự động - by Phong Trương";
            Width = 900;
            Height = 1020;
            StartPosition = FormStartPosition.CenterScreen;
            FormBorderStyle = FormBorderStyle.FixedSingle;
            MaximizeBox = false;
            Font = new Font("Segoe UI", 9.5f);
            // Lấy icon đã nhúng sẵn trong chính file .exe (khai báo qua ApplicationIcon trong .csproj),
            // không phụ thuộc file .ico rời cạnh exe nên không sợ thiếu file khi đóng gói/copy đi nơi khác.
            try { Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath); }
            catch { /* khong lay duoc icon thi bo qua, khong lam crash app */ }

            AllowDrop = true;
            DragEnter += MainForm_DragEnter;
            DragDrop += MainForm_DragDrop;

            BuildUi();
            BuildTrayIcon();
            LoadCascade();

            _previewTimer.Tick += (s, e) => { _previewTimer.Stop(); _ = RunPreviewAsync(); };
            ApplyTheme(ThemePalette.Light);

            FormClosing += MainForm_FormClosing;
        }

        // --- Kéo-thả ảnh/thư mục thẳng vào cửa sổ: tự động chọn và chạy xử lý ngay, khỏi cần bấm nút ---
        private void MainForm_DragEnter(object? sender, DragEventArgs e)
        {
            e.Effect = e.Data != null && e.Data.GetDataPresent(DataFormats.FileDrop)
                ? DragDropEffects.Copy : DragDropEffects.None;
        }

        private void MainForm_DragDrop(object? sender, DragEventArgs e)
        {
            if (e.Data == null || !e.Data.GetDataPresent(DataFormats.FileDrop)) return;
            var dropped = (string[])e.Data.GetData(DataFormats.FileDrop)!;

            var files = new List<string>();
            foreach (var p in dropped)
            {
                if (Directory.Exists(p))
                {
                    files.AddRange(Directory.GetFiles(p)
                        .Where(f => PhotoProcessor.ImageExtensions.Contains(Path.GetExtension(f).ToLower())));
                }
                else if (File.Exists(p) && PhotoProcessor.ImageExtensions.Contains(Path.GetExtension(p).ToLower()))
                {
                    files.Add(p);
                }
            }

            if (files.Count == 0)
            {
                MessageBox.Show("Không tìm thấy ảnh hợp lệ (jpg/png/bmp) trong nội dung vừa thả vào.", "Cảnh báo",
                    MessageBoxButtons.OK, MessageBoxIcon.Warning);
                return;
            }

            _selectedPaths.Clear();
            _selectedPaths.AddRange(files);
            _lblSelected.Text = files.Count == 1
                ? $"Đã chọn 1 ảnh (kéo-thả): {Path.GetFileName(files[0])}"
                : $"Đã chọn {files.Count} ảnh (kéo-thả)";
            ResetPreviewSource();

            // Kéo-thả nghĩa là muốn xử lý ngay, không cần bấm thêm nút "Bắt đầu xử lý"
            StartProcessing();
        }

        // --- Khay hệ thống: cho phép app chạy nền khi đang bật theo dõi thư mục ---
        private void BuildTrayIcon()
        {
            var menu = new ContextMenuStrip();
            menu.Items.Add("Mở cửa sổ", null, (s, e) => RestoreFromTray());
            menu.Items.Add(new ToolStripSeparator());
            menu.Items.Add("Thoát hẳn", null, (s, e) => { _forceClose = true; Close(); });

            _trayIcon = new NotifyIcon
            {
                Icon = Icon ?? SystemIcons.Application,
                Text = "Phần mềm cắt ảnh thẻ tự động",
                ContextMenuStrip = menu,
                Visible = false
            };
            _trayIcon.DoubleClick += (s, e) => RestoreFromTray();
        }

        private void RestoreFromTray()
        {
            Show();
            WindowState = FormWindowState.Normal;
            Activate();
            if (_trayIcon != null) _trayIcon.Visible = false;
        }

        private void MainForm_FormClosing(object? sender, FormClosingEventArgs e)
        {
            // Nếu đang bật theo dõi thư mục và người dùng bấm nút X (không phải "Thoát hẳn" từ khay),
            // thu nhỏ xuống khay hệ thống để việc theo dõi tiếp tục chạy nền thay vì thoát hẳn app.
            if (!_forceClose && _chkWatch.Checked && e.CloseReason == CloseReason.UserClosing)
            {
                e.Cancel = true;
                Hide();
                if (_trayIcon != null)
                {
                    _trayIcon.Visible = true;
                    _trayIcon.ShowBalloonTip(2500, "Vẫn đang chạy nền",
                        "Ứng dụng vẫn đang theo dõi thư mục. Bấm đúp vào biểu tượng khay hệ thống để mở lại.",
                        ToolTipIcon.Info);
                }
                return;
            }

            _processCts?.Cancel();
            _watcher?.Dispose();
            _trayIcon?.Dispose();
        }

        private void LoadCascade()
        {
            string baseDir = AppContext.BaseDirectory;
            _faceNet = PhotoProcessor.LoadFaceNet(baseDir);
            _faceCascade = PhotoProcessor.LoadCascade(baseDir);
		PhotoProcessor.LoadBgModel(baseDir);
            if (_faceNet == null && _faceCascade == null)
            {
                MessageBox.Show(
                    "Không tìm thấy file model nhận diện khuôn mặt nào (deploy.prototxt / caffemodel / haarcascade xml).\n" +
                    "Hãy đảm bảo các file này nằm cùng thư mục với file .exe.",
                    "Thiếu file model", MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
        }

        // =====================================================================
        // THEO DÕI THƯ MỤC (WATCH-FOLDER) — quăng ảnh vào thư mục là tự động xử lý
        // =====================================================================

        private void ChooseWatchFolder()
        {
            using var fbd = new FolderBrowserDialog { Description = "Chọn thư mục cần theo dõi" };
            if (fbd.ShowDialog() != DialogResult.OK) return;

            _watchDir = fbd.SelectedPath;
            _lblWatchStatus.Text = $"Thư mục: {_watchDir}";
            if (_chkWatch.Checked)
            {
                // Đổi thư mục trong lúc đang bật -> khởi động lại watcher với thư mục mới
                ToggleWatch(false);
                ToggleWatch(true);
            }
        }

        private void ToggleWatch(bool enable)
        {
            _watcher?.Dispose();
            _watcher = null;

            if (!enable) return;

            if (string.IsNullOrEmpty(_watchDir) || !Directory.Exists(_watchDir))
            {
                MessageBox.Show("Bạn cần chọn thư mục theo dõi trước.", "Cảnh báo",
                    MessageBoxButtons.OK, MessageBoxIcon.Warning);
                _chkWatch.Checked = false;
                return;
            }
            if (_faceNet == null && _faceCascade == null)
            {
                MessageBox.Show("Chưa nạp được bộ nhận diện khuôn mặt, không thể bật theo dõi.", "Lỗi",
                    MessageBoxButtons.OK, MessageBoxIcon.Error);
                _chkWatch.Checked = false;
                return;
            }

            try
            {
                _watcher = new FileSystemWatcher(_watchDir)
                {
                    IncludeSubdirectories = false,
                    NotifyFilter = NotifyFilters.FileName | NotifyFilters.LastWrite
                };
                _watcher.Created += (s, e) => HandleWatchedFile(e.FullPath);
                _watcher.Renamed += (s, e) => HandleWatchedFile(e.FullPath);
                _watcher.Error += (s, e) =>
                    AddResult($"[THEO DÕI - LỖI] Sự cố khi theo dõi thư mục: {e.GetException().Message}", null);
                _watcher.EnableRaisingEvents = true;
            }
            catch (Exception ex)
            {
                MessageBox.Show($"Không thể bật theo dõi thư mục: {ex.Message}", "Lỗi",
                    MessageBoxButtons.OK, MessageBoxIcon.Error);
                _watcher?.Dispose();
                _watcher = null;
                _chkWatch.Checked = false;
                return;
            }

            _lblWatchStatus.Text = $"Đang theo dõi: {_watchDir}";
            AddResult($"[THEO DÕI] Bắt đầu theo dõi thư mục: {_watchDir}", null);

            // Xử lý luôn các ảnh có sẵn trong thư mục từ trước khi bật theo dõi
            try
            {
                foreach (var f in Directory.GetFiles(_watchDir)
                    .Where(f => PhotoProcessor.ImageExtensions.Contains(Path.GetExtension(f).ToLower())))
                    HandleWatchedFile(f);
            }
            catch (Exception ex)
            {
                AddResult($"[THEO DÕI - LỖI] Không đọc được danh sách ảnh có sẵn: {ex.Message}", null);
            }
        }

        private void HandleWatchedFile(string path)
        {
            if (!PhotoProcessor.ImageExtensions.Contains(Path.GetExtension(path).ToLower())) return;

            lock (_watchLock)
            {
                if (_watchPending.Contains(path)) return;
                _watchPending.Add(path);
            }

            // Đọc các tùy chọn ngay trên luồng giao diện (an toàn), rồi mới xử lý ảnh ở luồng nền
            ProcessingOptions opt;
            try
            {
                opt = InvokeRequired ? (ProcessingOptions)Invoke(BuildOptionsFromUi) : BuildOptionsFromUi();
            }
            catch
            {
                opt = new ProcessingOptions();
            }

            Task.Run(() =>
            {
                try
                {
                    WaitForFileReady(path);
                    if (!File.Exists(path)) return;

                    string outDir = _outputDir ?? Path.Combine(_watchDir!, "AnhThe3x4");
                    var (success, message, outPath) = PhotoProcessor.ProcessFile(path, outDir, _faceNet, _faceCascade, opt);

                    if (success)
                    {
                        AddResult($"[TỰ ĐỘNG] {Path.GetFileName(path)} -> đã xử lý xong", outPath);
                        try { _trayIcon?.ShowBalloonTip(1500, "Đã xử lý xong", Path.GetFileName(path), ToolTipIcon.Info); }
                        catch { /* bo qua loi balloon tip khong quan trong */ }
                    }
                    else
                    {
                        AddResult($"[TỰ ĐỘNG - LỖI] {Path.GetFileName(path)}: {message}", null);
                    }
                }
                catch (Exception ex)
                {
                    // Bắt mọi lỗi bất ngờ ở luồng nền — tuyệt đối không được để lọt ra ngoài Task.Run,
                    // nếu không cả ứng dụng có thể bị đóng đột ngột.
                    AddResult($"[TỰ ĐỘNG - LỖI] {Path.GetFileName(path)}: {ex.Message}", null);
                }
                finally
                {
                    lock (_watchLock) { _watchPending.Remove(path); }
                }
            });
        }

        // Đợi cho đến khi file được ghi/copy xong hoàn toàn (kích thước ổn định), tránh xử lý file dở dang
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
                        return;
                    }
                    lastSize = size;
                }
                catch { /* file đang bị khóa bởi tiến trình khác, thử lại sau */ }
                Thread.Sleep(400);
                waited += 400;
            }
        }

        private ProcessingOptions BuildOptionsFromUi()
        {
            return new ProcessingOptions
            {
                OutputWidth = (int)_numWidth.Value,
                OutputHeight = (int)_numHeight.Value,
                HeadRatio = (double)_numHeadRatio.Value / 100.0,
                VerticalPos = (double)_numVerticalPos.Value / 100.0,
                Brightness = (int)_numBrightness.Value,
                SmoothStrength = (double)_numSmooth.Value / 100.0,
                BlemishStrength = (double)_numBlemish.Value / 100.0,
                RemoveBackground = _chkRemoveBg.Checked,
                BackgroundColor = GetSelectedBgColor(),
                StripLeadingNumber = _chkStripNumber.Checked
            };
        }

        // =====================================================================
        // GIAO DIỆN
        // =====================================================================

        private void BuildUi()
        {
            // --- Header ---
            _pnlHeader.Left = 0; _pnlHeader.Top = 0; _pnlHeader.Width = 900; _pnlHeader.Height = 72;
            _pnlHeader.Paint += (s, e) =>
            {
                var rect = _pnlHeader.ClientRectangle;
                using var brush = new LinearGradientBrush(
                    new Rectangle(0, 0, rect.Width + 1, rect.Height + 1),
                    _theme.HeaderTop, _theme.HeaderBottom, LinearGradientMode.Horizontal);
                e.Graphics.FillRectangle(brush, rect);
            };

            _lblTitle.Text = "PHẦN MỀM CẮT ẢNH THẺ TỰ ĐỘNG";
            _lblTitle.Font = new Font("Segoe UI", 15f, FontStyle.Bold);
            _lblTitle.ForeColor = Color.White;
            _lblTitle.BackColor = Color.Transparent;
            _lblTitle.AutoSize = false;
            _lblTitle.Left = 20; _lblTitle.Top = 12; _lblTitle.Width = 530; _lblTitle.Height = 30;
            _lblTitle.TextAlign = ContentAlignment.MiddleLeft;

            _lblAuthor.Text = "by Phong Trương";
            _lblAuthor.Font = new Font("Segoe UI", 10f, FontStyle.Italic);
            _lblAuthor.ForeColor = Color.FromArgb(190, 200, 220);
            _lblAuthor.BackColor = Color.Transparent;
            _lblAuthor.AutoSize = false;
            _lblAuthor.Left = 20; _lblAuthor.Top = 42; _lblAuthor.Width = 300; _lblAuthor.Height = 22;
            _lblAuthor.TextAlign = ContentAlignment.MiddleLeft;

            _btnThemeLight.Text = "☀ Sáng";
            _btnThemeDark.Text = "🌙 Tối";
            _btnThemeModern.Text = "✨ Hiện đại";
            int tTop = 14, tH = 26;
            _btnThemeLight.SetBounds(560, tTop, 90, tH);
            _btnThemeDark.SetBounds(656, tTop, 90, tH);
            _btnThemeModern.SetBounds(752, tTop, 110, tH);
            foreach (var b in new[] { _btnThemeLight, _btnThemeDark, _btnThemeModern })
            {
                b.FlatStyle = FlatStyle.Flat;
                b.ForeColor = Color.White;
                b.BackColor = Color.FromArgb(48, 55, 74);
                b.FlatAppearance.BorderColor = Color.FromArgb(150, 158, 180);
                b.FlatAppearance.BorderSize = 1;
                b.FlatAppearance.MouseOverBackColor = Color.FromArgb(68, 76, 100);
                b.Cursor = Cursors.Hand;
                b.Font = new Font("Segoe UI", 8.75f);
            }
            _btnThemeLight.Click += (s, e) => ApplyTheme(ThemePalette.Light);
            _btnThemeDark.Click += (s, e) => ApplyTheme(ThemePalette.Dark);
            _btnThemeModern.Click += (s, e) => ApplyTheme(ThemePalette.Modern);

            _pnlHeader.Controls.AddRange(new Control[] { _lblTitle, _lblAuthor, _btnThemeLight, _btnThemeDark, _btnThemeModern });

            // --- Khu chọn nguồn ---
            _grpSource.Text = "1. Chọn ảnh";
            _grpSource.SetBounds(15, 85, 865, 85);
            _grpSource.Font = new Font("Segoe UI", 9.5f, FontStyle.Bold);

            var btnFile = MakeButton("Chọn ảnh...", 15, 25, 130, true);
            btnFile.Click += (s, e) => ChooseFile();
            var btnFolder = MakeButton("Chọn thư mục ảnh...", 155, 25, 170, true);
            btnFolder.Click += (s, e) => ChooseFolder();

            _lblSelected.Text = "Chưa chọn ảnh/thư mục nào";
            _lblSelected.Font = new Font("Segoe UI", 9.5f, FontStyle.Regular);
            _lblSelected.Left = 340; _lblSelected.Top = 30; _lblSelected.Width = 500;
            _normalLabels.Add(_lblSelected);

            var lblDragHint = new Label
            {
                Text = "💡 Mẹo: có thể kéo-thả ảnh hoặc cả thư mục thẳng vào cửa sổ này để xử lý ngay lập tức, khỏi cần bấm nút",
                Left = 15, Top = 60, Width = 800, Font = new Font("Segoe UI", 8.5f, FontStyle.Italic)
            };
            _hintLabels.Add(lblDragHint);

            _grpSource.Controls.AddRange(new Control[] { btnFile, btnFolder, _lblSelected, lblDragHint });

            // --- Khu tùy chọn ---
            _grpOpt.Text = "2. Tùy chọn";
            _grpOpt.SetBounds(15, 180, 865, 275);
            _grpOpt.Font = new Font("Segoe UI", 9.5f, FontStyle.Bold);
            var optFont = new Font("Segoe UI", 9.5f, FontStyle.Regular);

            var lblW = new Label { Text = "Chiều rộng (px):", Left = 15, Top = 32, Width = 110, Font = optFont };
            _numWidth.Minimum = 50; _numWidth.Maximum = 8000; _numWidth.Value = 2442;
            _numWidth.Left = 130; _numWidth.Top = 29; _numWidth.Width = 80; _numWidth.Font = optFont;

            var lblH = new Label { Text = "Chiều cao (px):", Left = 225, Top = 32, Width = 110, Font = optFont };
            _numHeight.Minimum = 50; _numHeight.Maximum = 8000; _numHeight.Value = 3256;
            _numHeight.Left = 340; _numHeight.Top = 29; _numHeight.Width = 80; _numHeight.Font = optFont;

            var btnOutDir = MakeButton("Chọn thư mục lưu kết quả...", 480, 27, 220, false);
            btnOutDir.Click += (s, e) => ChooseOutputDir();

            var lblHeadRatio = new Label { Text = "Độ rộng khung (đầu chiếm % khung):", Left = 15, Top = 68, Width = 230, Font = optFont };
            _numHeadRatio.Minimum = 20; _numHeadRatio.Maximum = 75; _numHeadRatio.Value = 42;
            _numHeadRatio.Left = 250; _numHeadRatio.Top = 65; _numHeadRatio.Width = 60; _numHeadRatio.Font = optFont;
            var lblHeadRatioHint = new Label
            {
                Text = "(số nhỏ = khung rộng, thấy vai | số lớn = cận mặt)",
                Left = 320, Top = 68, Width = 340, Font = optFont
            };

            var lblTopMargin = new Label { Text = "Vị trí mặt theo chiều dọc (%, 50 = chính giữa):", Left = 15, Top = 100, Width = 270, Font = optFont };
            _numVerticalPos.Minimum = 20; _numVerticalPos.Maximum = 80; _numVerticalPos.Value = 50;
            _numVerticalPos.Left = 290; _numVerticalPos.Top = 97; _numVerticalPos.Width = 60; _numVerticalPos.Font = optFont;
            var lblTopMarginHint = new Label
            {
                Text = "(số nhỏ = mặt lên cao | số lớn = mặt xuống thấp)",
                Left = 360, Top = 100, Width = 340, Font = optFont
            };

            var lblBrightness = new Label { Text = "Độ sáng (-100..100):", Left = 15, Top = 130, Width = 150, Font = optFont };
            _numBrightness.Minimum = -100; _numBrightness.Maximum = 100; _numBrightness.Value = 0;
            _numBrightness.Left = 165; _numBrightness.Top = 127; _numBrightness.Width = 60; _numBrightness.Font = optFont;

            var lblSmooth = new Label { Text = "Làm mịn da (%, 0 = tắt):", Left = 250, Top = 130, Width = 180, Font = optFont };
            _numSmooth.Minimum = 0; _numSmooth.Maximum = 100; _numSmooth.Value = 0;
            _numSmooth.Left = 435; _numSmooth.Top = 127; _numSmooth.Width = 60; _numSmooth.Font = optFont;

            var lblBlemish = new Label { Text = "Cà mụn / xóa vết (%, 0 = tắt):", Left = 15, Top = 164, Width = 200, Font = optFont };
            _numBlemish.Minimum = 0; _numBlemish.Maximum = 100; _numBlemish.Value = 0;
            _numBlemish.Left = 220; _numBlemish.Top = 161; _numBlemish.Width = 60; _numBlemish.Font = optFont;

            _chkRemoveBg.Text = "Xóa nền";
            _chkRemoveBg.Left = 300; _chkRemoveBg.Top = 162; _chkRemoveBg.Width = 90; _chkRemoveBg.Font = optFont;
            _chkRemoveBg.CheckedChanged += (s, e) => { _cmbBgColor.Enabled = _chkRemoveBg.Checked; QueuePreview(); };

            var lblBgColor = new Label { Text = "Màu nền:", Left = 400, Top = 164, Width = 65, Font = optFont };
            _cmbBgColor.Left = 465; _cmbBgColor.Top = 160; _cmbBgColor.Width = 170; _cmbBgColor.Font = optFont;
            _cmbBgColor.DropDownStyle = ComboBoxStyle.DropDownList;
            _cmbBgColor.Items.AddRange(new object[] { "Trắng", "Xanh dương nhạt", "Xanh dương đậm", "Đỏ", "Xám nhạt" });
            _cmbBgColor.SelectedIndex = 0;
            _cmbBgColor.Enabled = false;
            _cmbBgColor.SelectedIndexChanged += (s, e) => QueuePreview();

            _chkStripNumber.Text = "Bỏ số thứ tự ở đầu tên file khi lưu (VD: \"2425 Võ Anh Thành\" -> \"Võ Anh Thành\")";
            _chkStripNumber.Left = 15; _chkStripNumber.Top = 198; _chkStripNumber.Width = 550; _chkStripNumber.Font = optFont;
            _chkStripNumber.Checked = true;
            _chkStripNumber.CheckedChanged += (s, e) => QueuePreview();

            _lblOutDir.Text = "Mặc định: lưu vào thư mục con \"AnhThe3x4\" cạnh ảnh gốc";
            _lblOutDir.Left = 15; _lblOutDir.Top = 228; _lblOutDir.Width = 820; _lblOutDir.Font = optFont;

            foreach (var lbl in new[] { lblHeadRatioHint, lblTopMarginHint }) _hintLabels.Add(lbl);
            foreach (var lbl in new[] { lblW, lblH, lblHeadRatio, lblTopMargin, lblBrightness, lblSmooth, lblBlemish, lblBgColor })
                _normalLabels.Add(lbl);
            _hintLabels.Add(_lblOutDir);

            _numHeadRatio.ValueChanged += (s, e) => { _previewFaceBox = null; QueuePreview(); };
            _numVerticalPos.ValueChanged += (s, e) => QueuePreview();
            _numBrightness.ValueChanged += (s, e) => QueuePreview();
            _numSmooth.ValueChanged += (s, e) => QueuePreview();
            _numBlemish.ValueChanged += (s, e) => QueuePreview();
            _numWidth.ValueChanged += (s, e) => QueuePreview();
            _numHeight.ValueChanged += (s, e) => QueuePreview();

            _grpOpt.Controls.AddRange(new Control[] {
                lblW, _numWidth, lblH, _numHeight, btnOutDir,
                lblHeadRatio, _numHeadRatio, lblHeadRatioHint,
                lblTopMargin, _numVerticalPos, lblTopMarginHint,
                lblBrightness, _numBrightness, lblSmooth, _numSmooth,
                lblBlemish, _numBlemish, _chkRemoveBg, lblBgColor, _cmbBgColor,
                _chkStripNumber, _lblOutDir
            });

            // --- Khu tự động hóa: theo dõi thư mục ---
            _grpAuto.Text = "3. Tự động hóa (theo dõi thư mục)";
            _grpAuto.SetBounds(15, 465, 865, 95);
            _grpAuto.Font = new Font("Segoe UI", 9.5f, FontStyle.Bold);

            _chkWatch.Text = "Bật theo dõi thư mục — cứ quăng ảnh mới vào là tự động xử lý, không cần mở tay";
            _chkWatch.Left = 15; _chkWatch.Top = 28; _chkWatch.Width = 700; _chkWatch.Font = optFont;
            _chkWatch.CheckedChanged += (s, e) => ToggleWatch(_chkWatch.Checked);

            var btnWatchFolder = MakeButton("Chọn thư mục theo dõi...", 15, 55, 200, false);
            btnWatchFolder.Click += (s, e) => ChooseWatchFolder();

            _lblWatchStatus.Text = "Chưa chọn thư mục theo dõi";
            _lblWatchStatus.Left = 225; _lblWatchStatus.Top = 60; _lblWatchStatus.Width = 620; _lblWatchStatus.Font = optFont;
            _normalLabels.Add(_lblWatchStatus);

            _grpAuto.Controls.AddRange(new Control[] { _chkWatch, btnWatchFolder, _lblWatchStatus });
            _secondaryButtons.Add(btnWatchFolder);

            // --- Nút chạy & nút dừng ---
            _btnRun.Text = "▶  Bắt đầu xử lý";
            _btnRun.SetBounds(15, 570, 200, 38);
            _btnRun.FlatStyle = FlatStyle.Flat;
            _btnRun.FlatAppearance.BorderSize = 0;
            _btnRun.ForeColor = Color.White;
            _btnRun.Font = new Font("Segoe UI", 10.5f, FontStyle.Bold);
            _btnRun.Cursor = Cursors.Hand;
            _btnRun.Click += (s, e) => StartProcessing();

            _btnStop.Text = "⏹  Dừng";
            _btnStop.SetBounds(225, 570, 125, 38);
            _btnStop.FlatStyle = FlatStyle.Flat;
            _btnStop.FlatAppearance.BorderSize = 0;
            _btnStop.BackColor = Color.FromArgb(180, 184, 194);
            _btnStop.ForeColor = Color.White;
            _btnStop.Font = new Font("Segoe UI", 10f, FontStyle.Bold);
            _btnStop.Cursor = Cursors.Hand;
            _btnStop.Enabled = false;
            _btnStop.Click += (s, e) => StopProcessing();

            _lblRunProgress.Text = "";
            _lblRunProgress.SetBounds(362, 579, 515, 22);
            _lblRunProgress.Font = new Font("Segoe UI", 9.5f);
            _normalLabels.Add(_lblRunProgress);

            var lblPreviewTitle = new Label
            {
                Text = "Xem trước trực tiếp (khung 3x4)", Left = 15, Top = 620, Width = 270,
                Font = new Font("Segoe UI", 9.5f, FontStyle.Bold)
            };
            var lblResultsTitle = new Label
            {
                Text = "Danh sách kết quả (bấm để xem)", Left = 310, Top = 620, Width = 300,
                Font = new Font("Segoe UI", 9.5f, FontStyle.Bold)
            };
            _normalLabels.Add(lblPreviewTitle);
            _normalLabels.Add(lblResultsTitle);

            // --- Preview đúng tỉ lệ 3x4, tự cập nhật khi chỉnh tùy chọn ---
            _picPreview.SetBounds(15, 645, 225, 300);
            _picPreview.BorderStyle = BorderStyle.FixedSingle;
            _picPreview.SizeMode = PictureBoxSizeMode.Zoom;

            _lblPreviewHint.Text = "Tự cập nhật khi chỉnh tùy chọn, hoặc kéo-thả ảnh vào cửa sổ này";
            _lblPreviewHint.Font = new Font("Segoe UI", 8f, FontStyle.Italic);
            _lblPreviewHint.SetBounds(15, 948, 225, 45);
            _hintLabels.Add(_lblPreviewHint);

            // --- Danh sách kết quả ---
            _lstResults.SetBounds(255, 645, 625, 300);
            _lstResults.Font = new Font("Consolas", 9.5f);
            _lstResults.BorderStyle = BorderStyle.FixedSingle;
            _lstResults.SelectedIndexChanged += (s, e) => ShowSelectedPreview();

            Controls.AddRange(new Control[] {
                _pnlHeader, _grpSource, _grpOpt, _grpAuto, _btnRun, _btnStop, _lblRunProgress,
                lblPreviewTitle, lblResultsTitle,
                _picPreview, _lblPreviewHint, _lstResults
            });

            _primaryButtons.Add(btnFile);
            _primaryButtons.Add(btnFolder);
            _secondaryButtons.Add(btnOutDir);
        }

        private Button MakeButton(string text, int left, int top, int width, bool filled)
        {
            var btn = new Button
            {
                Text = text, Left = left, Top = top, Width = width, Height = 30,
                FlatStyle = FlatStyle.Flat,
                Font = new Font("Segoe UI", 9.5f),
                Cursor = Cursors.Hand,
                Tag = filled ? "primary" : "secondary"
            };
            btn.FlatAppearance.BorderSize = filled ? 0 : 1;
            return btn;
        }

        // --- Áp dụng theme cho toàn bộ giao diện ---
        private void ApplyTheme(ThemePalette theme)
        {
            _theme = theme;
            BackColor = theme.FormBack;
            _pnlHeader.Invalidate();

            _grpSource.BackColor = theme.GroupBack; _grpSource.ForeColor = theme.GroupText;
            _grpOpt.BackColor = theme.GroupBack; _grpOpt.ForeColor = theme.GroupText;
            _grpAuto.BackColor = theme.GroupBack; _grpAuto.ForeColor = theme.GroupText;

            foreach (var lbl in _normalLabels) { lbl.ForeColor = theme.LabelText; lbl.BackColor = Color.Transparent; }
            foreach (var lbl in _hintLabels) { lbl.ForeColor = theme.HintText; lbl.BackColor = Color.Transparent; }

            foreach (var num in new NumericUpDown[] { _numWidth, _numHeight, _numHeadRatio, _numVerticalPos, _numBrightness, _numSmooth, _numBlemish })
            {
                num.BackColor = theme.InputBack; num.ForeColor = theme.InputText;
            }
            _cmbBgColor.BackColor = theme.InputBack; _cmbBgColor.ForeColor = theme.InputText;
            _chkRemoveBg.ForeColor = theme.LabelText; _chkRemoveBg.BackColor = Color.Transparent;
            _chkStripNumber.ForeColor = theme.LabelText; _chkStripNumber.BackColor = Color.Transparent;
            _chkWatch.ForeColor = theme.LabelText; _chkWatch.BackColor = Color.Transparent;

            _lstResults.BackColor = theme.ListBack; _lstResults.ForeColor = theme.ListText;
            _picPreview.BackColor = theme.PreviewBack;

            foreach (var b in _primaryButtons)
            {
                b.BackColor = theme.Accent; b.ForeColor = Color.White;
                b.FlatAppearance.BorderSize = 0;
            }
            foreach (var b in _secondaryButtons)
            {
                b.BackColor = theme.GroupBack; b.ForeColor = theme.Accent;
                b.FlatAppearance.BorderColor = theme.Accent; b.FlatAppearance.BorderSize = 1;
            }
            _btnRun.BackColor = theme.RunButton;

            // Nhấn nổi nút theme đang chọn bằng màu accent, các nút còn lại về màu nền mặc định
            foreach (var b in new[] { _btnThemeLight, _btnThemeDark, _btnThemeModern })
            {
                b.BackColor = Color.FromArgb(48, 55, 74);
                b.FlatAppearance.BorderSize = 1;
            }
            var active = theme.Name switch
            {
                "Tối" => _btnThemeDark,
                "Hiện đại" => _btnThemeModern,
                _ => _btnThemeLight
            };
            active.BackColor = theme.Accent;
            active.FlatAppearance.BorderSize = 2;

            Invalidate(true);
        }

        // =====================================================================
        // XỬ LÝ SỰ KIỆN GIAO DIỆN
        // =====================================================================

        private void ChooseFile()
        {
            using var ofd = new OpenFileDialog
            {
                Title = "Chọn ảnh",
                Filter = "Ảnh|*.jpg;*.jpeg;*.png;*.bmp|Tất cả|*.*"
            };
            if (ofd.ShowDialog() == DialogResult.OK)
            {
                _selectedPaths.Clear();
                _selectedPaths.Add(ofd.FileName);
                _lblSelected.Text = $"Đã chọn 1 ảnh: {Path.GetFileName(ofd.FileName)}";
                ResetPreviewSource();
            }
        }

        private void ChooseFolder()
        {
            using var fbd = new FolderBrowserDialog { Description = "Chọn thư mục ảnh" };
            if (fbd.ShowDialog() == DialogResult.OK)
            {
                string[] exts = { ".jpg", ".jpeg", ".png", ".bmp" };
                var files = Directory.GetFiles(fbd.SelectedPath)
                    .Where(f => exts.Contains(Path.GetExtension(f).ToLower()))
                    .ToList();

                if (files.Count == 0)
                {
                    MessageBox.Show("Thư mục không có ảnh hợp lệ (jpg/png/bmp).", "Cảnh báo",
                        MessageBoxButtons.OK, MessageBoxIcon.Warning);
                    return;
                }
                _selectedPaths.Clear();
                _selectedPaths.AddRange(files);
                _lblSelected.Text = $"Đã chọn thư mục: {files.Count} ảnh";
                ResetPreviewSource();
            }
        }

        private void ChooseOutputDir()
        {
            using var fbd = new FolderBrowserDialog { Description = "Chọn thư mục lưu kết quả" };
            if (fbd.ShowDialog() == DialogResult.OK)
            {
                _outputDir = fbd.SelectedPath;
                _lblOutDir.Text = $"Lưu vào: {_outputDir}";
            }
        }

        private void ResetPreviewSource()
        {
            _previewImagePath = _selectedPaths.Count > 0 ? _selectedPaths[0] : null;
            _previewFaceBox = null;
            QueuePreview();
        }

        private void QueuePreview()
        {
            _previewTimer.Stop();
            _previewTimer.Start();
        }

        private Color GetSelectedBgColor()
        {
            return (_cmbBgColor.SelectedItem as string) switch
            {
                "Xanh dương nhạt" => Color.FromArgb(179, 214, 255),
                "Xanh dương đậm" => Color.FromArgb(0, 90, 160),
                "Đỏ" => Color.FromArgb(200, 30, 40),
                "Xám nhạt" => Color.FromArgb(220, 220, 220),
                _ => Color.White
            };
        }

        // Xem trước trực tiếp bằng ảnh đầu tiên đã chọn, với các tùy chọn hiện tại
        private async Task RunPreviewAsync()
        {
            if (_previewImagePath == null) return;
            if (_faceNet == null && _faceCascade == null) return;

            if (_previewBusy)
            {
                QueuePreview();
                return;
            }
            _previewBusy = true;

            try
            {
                string path = _previewImagePath;
                var opt = BuildOptionsFromUi();

                Bitmap? bmp = await Task.Run(() =>
                {
                    try
                    {
                        if (_previewFaceBox == null)
                            _previewFaceBox = PhotoProcessor.DetectLargestFace(path, _faceNet, _faceCascade);
                        if (_previewFaceBox == null) return null;

                        using var src = PhotoProcessor.LoadBitmapNoLock(path);
                        return PhotoProcessor.CropIdPhoto(src, _previewFaceBox.Value, opt.OutputWidth, opt.OutputHeight,
                            opt.VerticalPos, opt.HeadRatio, opt.Brightness, opt.SmoothStrength, opt.BlemishStrength,
                            opt.RemoveBackground, opt.BackgroundColor);
                    }
                    catch
                    {
                        return null;
                    }
                });

                if (bmp != null)
                {
                    _picPreview.Image?.Dispose();
                    _picPreview.Image = bmp;
                }
            }
            finally
            {
                _previewBusy = false;
            }
        }

        private void StopProcessing()
        {
            if (_processCts == null || _processCts.IsCancellationRequested) return;
            _processCts.Cancel();
            _btnStop.Enabled = false;
            _btnStop.Text = "Đang dừng...";
            _lblRunProgress.Text = "Đang dừng sau khi xong ảnh hiện tại...";
        }

        private void UpdateStopButtonVisual(bool running)
        {
            if (InvokeRequired) { Invoke(() => UpdateStopButtonVisual(running)); return; }
            _btnStop.Enabled = running;
            _btnStop.BackColor = running
                ? Color.FromArgb(220, 38, 38)
                : Color.FromArgb(165, 170, 180);
            if (!running) _btnStop.Text = "⏹  Dừng";
        }

        private void SetRunProgress(string text)
        {
            if (InvokeRequired) { Invoke(() => SetRunProgress(text)); return; }
            _lblRunProgress.Text = text;
        }

        private async void StartProcessing()
        {
            if (_processCts != null)
            {
                MessageBox.Show("Đang xử lý ảnh. Bấm \"Dừng\" nếu muốn hủy lượt hiện tại.", "Đang chạy",
                    MessageBoxButtons.OK, MessageBoxIcon.Information);
                return;
            }
            if (_faceNet == null && _faceCascade == null)
            {
                MessageBox.Show("Chưa nạp được bộ nhận diện khuôn mặt nào. Kiểm tra lại các file model.",
                    "Lỗi", MessageBoxButtons.OK, MessageBoxIcon.Error);
                return;
            }
            if (_selectedPaths.Count == 0)
            {
                MessageBox.Show("Bạn chưa chọn ảnh hoặc thư mục nào.", "Cảnh báo",
                    MessageBoxButtons.OK, MessageBoxIcon.Warning);
                return;
            }

            var opt = BuildOptionsFromUi();
            var paths = _selectedPaths.ToList();

            _processCts = new CancellationTokenSource();
            var token = _processCts.Token;

            _btnRun.Enabled = false;
            UpdateStopButtonVisual(true);
            _lstResults.Items.Clear();
            _picPreview.Image?.Dispose();
            _picPreview.Image = null;

            string? lastOutput = null;
            int okCount = 0;
            int processedCount = 0;
            bool cancelled = false;

            try
            {
                await Task.Run(() =>
                {
                    foreach (var path in paths)
                    {
                        if (token.IsCancellationRequested)
                        {
                            cancelled = true;
                            break;
                        }

                        processedCount++;
                        SetRunProgress($"Đang xử lý {processedCount}/{paths.Count}: {Path.GetFileName(path)}");

                        string outDir = _outputDir ?? Path.Combine(Path.GetDirectoryName(Path.GetFullPath(path))!, "AnhThe3x4");
                        var (success, message, outPath) = PhotoProcessor.ProcessFile(path, outDir, _faceNet, _faceCascade, opt);
                        if (success)
                        {
                            okCount++;
                            lastOutput = outPath;
                            AddResult($"[OK] {Path.GetFileName(path)}", outPath);
                        }
                        else
                        {
                            AddResult($"[LỖI] {Path.GetFileName(path)}: {message}", null);
                        }
                    }
                });

                if (cancelled || token.IsCancellationRequested)
                {
                    AddResult($"--- Đã dừng: {okCount}/{processedCount} ảnh thành công (tổng {paths.Count} ảnh) ---", null);
                    SetRunProgress($"Đã dừng ({processedCount}/{paths.Count} ảnh)");
                }
                else
                {
                    AddResult($"--- Hoàn tất: {okCount}/{paths.Count} ảnh thành công ---", null);
                    SetRunProgress($"Hoàn tất: {okCount}/{paths.Count} ảnh");
                }

                if (lastOutput != null && File.Exists(lastOutput))
                {
                    using var img = Image.FromFile(lastOutput);
                    _picPreview.Image?.Dispose();
                    _picPreview.Image = new Bitmap(img);
                }
            }
            finally
            {
                _processCts?.Dispose();
                _processCts = null;
                UpdateStopButtonVisual(false);
                _btnRun.Enabled = true;
            }
        }

        private void AddResult(string display, string? outputPath)
        {
            if (InvokeRequired) { Invoke(() => AddResult(display, outputPath)); return; }
            var item = new ResultItem { Display = display, OutputPath = outputPath };
            _lstResults.Items.Add(item);
            _lstResults.SelectedIndex = _lstResults.Items.Count - 1;
            _lstResults.TopIndex = _lstResults.Items.Count - 1;
        }

        private void ShowSelectedPreview()
        {
            if (_lstResults.SelectedItem is not ResultItem item) return;
            if (item.OutputPath == null || !File.Exists(item.OutputPath))
            {
                _picPreview.Image = null;
                return;
            }
            using var img = Image.FromFile(item.OutputPath);
            _picPreview.Image?.Dispose();
            _picPreview.Image = new Bitmap(img);
        }

    }
}
