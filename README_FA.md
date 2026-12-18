# راه‌اندازی BTC Options Intelligence

## روش پیشنهادی: Streamlit Community Cloud
1. فایل‌های `app.py` و `requirements.txt` را در یک مخزن GitHub قرار دهید.
2. در Streamlit Community Cloud با GitHub وارد شوید.
3. گزینه **New app** را انتخاب کنید.
4. مخزن، branch و مسیر `app.py` را انتخاب و Deploy کنید.
5. پس از Deploy، لینک اختصاصی اپلیکیشن را در مرورگر کامپیوتر یا موبایل باز کنید.

## اجرای محلی
```bash
pip install -r requirements.txt
streamlit run app.py
```

## نکات
- این نسخه از endpointهای عمومی Deribit استفاده می‌کند و API key لازم ندارد.
- داده‌ها برای ۶۰ ثانیه cache می‌شوند؛ با دکمه Fetch می‌توانید cache را پاک و داده تازه دریافت کنید.
- نسخه فعلی تحلیل توصیفی ارائه می‌کند؛ احتمال‌های جهت‌دار تا زمان تهیه تاریخچه و Backtest معتبر نمایش داده نمی‌شوند.
- اپلیکیشن برای کارکرد دائمی باید روی یک سرویس میزبانی شود؛ اجرای محلی یا Colab به‌تنهایی لینک دائمی عمومی ایجاد نمی‌کند.
