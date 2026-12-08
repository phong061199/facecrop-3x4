using System.Runtime.InteropServices;

namespace FaceCrop3x4
{
    internal static class Program
    {
        [DllImport("kernel32.dll")]
        private static extern bool AttachConsole(int dwProcessId);
        private const int ATTACH_PARENT_PROCESS = -1;

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool AllocConsole();

        [STAThread]
        static void Main(string[] args)
        {
            // Có tham số dòng lệnh -> chạy chế độ CLI (không mở giao diện), dùng cho n8n / Task Scheduler / script
            if (args.Length > 0)
            {
                EnsureConsole();

                if (args[0] is "--help" or "-h" or "/?")
                {
                    CliRunner.PrintHelp();
                    return;
                }

                int exitCode = CliRunner.Run(args);
                Environment.Exit(exitCode);
                return;
            }

            // Không có tham số -> mở giao diện đồ họa như bình thường
            Application.ThreadException += (s, e) => ShowFatalError(e.Exception);
            Application.SetUnhandledExceptionMode(UnhandledExceptionMode.CatchException);
            AppDomain.CurrentDomain.UnhandledException += (s, e) =>
            {
                if (e.ExceptionObject is Exception ex) ShowFatalError(ex);
            };

            ApplicationConfiguration.Initialize();
            Application.Run(new MainForm());
        }

        // Hiện lỗi rõ ràng thay vì để app tắt lặng lẽ không rõ nguyên nhân
        private static void ShowFatalError(Exception ex)
        {
            try
            {
                MessageBox.Show(
                    $"Đã xảy ra lỗi ngoài dự kiến:\n\n{ex.Message}\n\nChi tiết:\n{ex}",
                    "Lỗi", MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
            catch { /* không làm gì thêm được nếu ngay cả việc hiện thông báo cũng lỗi */ }
        }

        // Gắn vào console của tiến trình cha (cmd/PowerShell đang gọi file .exe) để in log ra đúng cửa sổ đó;
        // nếu không có (ví dụ chạy từ Task Scheduler) thì tự tạo 1 console mới.
        private static void EnsureConsole()
        {
            if (!AttachConsole(ATTACH_PARENT_PROCESS))
            {
                AllocConsole();
            }
        }
    }
}
