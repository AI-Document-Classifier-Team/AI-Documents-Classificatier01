# التشغيل على Windows وLinux

## Windows

1. ثبّت Python 3.10 أو أحدث، ثم شغّل `install_windows.bat`.
2. السكربت ينشئ `.venv`، يثبت `requirements.txt`، ويحاول أولًا استخدام Winget:
   `winget install -e --id UB-Mannheim.TesseractOCR`
3. إذا لم يتوفر Winget، ينزّل مثبت Tesseract Windows الرسمي من إصدارات UB Mannheim على GitHub، ويضعه داخل `tools/tesseract`.
4. تُنزّل ملفات اللغات `eng.traineddata` و`ara.traineddata` و`fra.traineddata` إلى `tools/tesseract/tessdata`.
5. شغّل `run_windows.bat`. يمكن تمرير خيارات مثل:

```bat
run_windows.bat --force-extract --fast
run_windows.bat --skip-benchmark --app
```

لا تحتاج PyMuPDF إلى DLL منفصلة عند تثبيته من `requirements.txt`: عجلة PyMuPDF الرسمية تحتوي المكونات الأصلية المطلوبة. كذلك لا تحتاج إلى إضافة Tesseract إلى PATH لأن البرنامج يكتشف النسخة المحلية تلقائيًا.

## Linux

```bash
chmod +x install_linux.sh run_linux.sh
./install_linux.sh
./run_linux.sh --force-extract --fast
```

يثبت المثبت حزم Tesseract الثلاث (`eng`, `ara`, `fra`) إضافة إلى Python وPyMuPDF وبقية المكتبات و`antiword` وLibreOffice لملفات `.doc` القديمة.

## بنية OCR المحلية على Windows

```text
tools/
└── tesseract/
    ├── tesseract.exe
    ├── *.dll
    └── tessdata/
        ├── eng.traineddata
        ├── ara.traineddata
        └── fra.traineddata
```

ملف `extractor.py` يعطي الأولوية لهذه النسخة المحلية، ثم يستخدم `TESSERACT_CMD`، ثم يبحث في PATH. لا تضع ملفات DLL يدويًا من نسخة مختلفة؛ ينسخ المثبت مجلد Tesseract المتوافق كاملًا.
