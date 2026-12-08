# 03. Crop ID photo to 3x4 (Cắt ảnh thẻ 3x4)

> **Category:** App · Running · **Languages:** `C# (.NET 8)` · **Runtime:** Windows Desktop (.NET WinForms)

## Overview
- **EN:** Desktop batch processor built with C# (.NET 8 WinForms), Emgu.CV (OpenCV), and ONNX (rmbg-1.4) to automate employee and student ID photo preparation for PVC card printing.
- **VI:** Phần mềm desktop viết bằng C# (.NET 8 WinForms) kết hợp Emgu.CV (OpenCV) và mô hình ONNX (rmbg-1.4) giúp xử lý ảnh thẻ nhân sự/học sinh hàng loạt chỉ trong vài giây trước khi in thẻ PVC.

## Preview

![Crop ID photo to 3x4](../../assets/cropphoto.png)

## Architecture & Execution Flow

```mermaid
flowchart TD
    A["Input Photo / Folder"] -->|"Auto EXIF Rotate"| B["Emgu.CV Face Detection"]
    B -->|"Haar / ResNet SSD"| C["Crop 3x4 Frame"]
    C -->|"Optional AI BG"| D["ONNX rmbg-1.4"]
    D -->|"Backdrop & Retouch"| E["Batch Export ID Photos"]
```

## Key Features & Modules
### English
- Automatic face detection (Haar Cascade / ResNet SSD) with precise 3x4 ID framing.
- Local AI background removal via ONNX (rmbg-1.4) and backdrop color swapping.
- Batch folder pipeline with EXIF orientation fix, exposure correction, and skin smoothing.

### Tiếng Việt
- Nhận diện khuôn mặt tự động bằng Haar Cascade / ResNet SSD và căn khung chuẩn 3x4.
- Tách nền AI cục bộ bằng mô hình ONNX (rmbg-1.4), đổi nền xanh/trắng nhanh chóng.
- Xử lý hàng loạt thư mục ảnh: tự xoay EXIF, cân bằng sáng và làm mịn da.

## Tech Stack
`C# WinForms`, `Emgu.CV`, `ONNX`

---
*Part of [Trương Quốc Phong's IT & Automation Portfolio](../../README.md).*
