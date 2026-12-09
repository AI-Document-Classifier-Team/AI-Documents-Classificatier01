

## Windows وLinux

للتثبيت على Windows شغّل `install_windows.bat`، ثم `run_windows.bat`. سيُنشئ المثبت بيئة `.venv`، يثبت مكتبات Python، ويثبت Tesseract محليًا داخل `tools/tesseract` مع اللغات `eng` و`ara` و`fra`. يستخدم Winget أولًا، ثم ينزّل مثبت UB Mannheim من GitHub إذا لم يتوفر Winget.

على Linux شغّل:

```bash
chmod +x install_linux.sh run_linux.sh
./install_linux.sh
./run_linux.sh --force-extract --fast
```

يكتشف البرنامج Tesseract المحلي تلقائيًا على Windows، أو Tesseract الموجود في PATH على Linux. لا تُنسخ DLLs عشوائية لـ PyMuPDF؛ تثبيت `pymupdf` من `requirements.txt` يثبت مكوناته الأصلية المتوافقة تلقائيًا. راجع `README_WINDOWS_LINUX.md` للتفاصيل.
