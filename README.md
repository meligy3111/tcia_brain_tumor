# Brain Tumor MRI Classification

For rubric coverage, comparative results, evaluation strategy, and team contribution template, see [PROJECT_REPORT.md](PROJECT_REPORT.md).

مشروع لتجهيز وتحليل صور الرنين المغناطيسي للدماغ وتصنيفها إلى أربع فئات:
`glioma`, `meningioma`, `notumor`, و `pituitary`.

يحتوي المشروع على تجارب تدريب باستخدام TensorFlow/Keras مثل VGG16 و ResNet50، وتجربة PyTorch مخصصة، بالإضافة إلى notebook لتحميل بيانات TCIA UPENN-GBM وتحويل ملفات DICOM إلى PNG.

## محتويات المشروع

| المسار | الوصف |
|---|---|
| `VGG.ipynb` | تدريب نموذج VGG16 بنقل التعلم على صور MRI بحجم `224x224`. |
| `ResNet50.ipynb` | تدريب نموذج ResNet50 بنقل التعلم وحفظ النموذج في `tumor_model.keras`. |
| `3D U-net.ipynb` | تجربة PyTorch لتدريب نموذج تصنيف مخصص باسم `BrainTumorCNN` وحفظ أفضل وزن في `best_model.pth`. |
| `scraping.ipynb` | تحميل metadata و DICOM من TCIA UPENN-GBM وتحويل DICOM إلى PNG. |
| `archive/Training` | صور التدريب المقسمة حسب الفئة. |
| `archive/Testing` | صور الاختبار المقسمة حسب الفئة. |
| `tcia_brain_tumor_dicom` | ملفات DICOM المحملة من TCIA. |
| `tcia_brain_tumor_png` | نسخ PNG المحولة من ملفات DICOM. |
| `metadata` | ملفات CSV الخاصة ببيانات TCIA والتحويل إلى PNG. |
| `best_model.pth` | أوزان أفضل نموذج PyTorch. |
| `tumor_model.keras` | نموذج Keras محفوظ. |
| `training_history.png` | منحنيات التدريب والاختبار الناتجة من تجربة PyTorch. |
| `confusion_matrix.png` | مصفوفة الالتباس الناتجة من التقييم. |

## البيانات

### بيانات التصنيف

البيانات الأساسية موجودة داخل `archive` بالشكل التالي:

```text
archive/
  Training/
    glioma/       1400 image
    meningioma/   1400 image
    notumor/      1400 image
    pituitary/    1400 image
  Testing/
    glioma/        400 image
    meningioma/    400 image
    notumor/       400 image
    pituitary/     400 image
```

الإجمالي:
- التدريب: `5600` صورة.
- الاختبار: `1600` صورة.
- عدد الفئات: `4`.

### بيانات TCIA UPENN-GBM

يحتوي المشروع أيضًا على بيانات TCIA بصيغة DICOM ثم PNG:

| المريض | عدد ملفات DICOM | عدد ملفات PNG |
|---|---:|---:|
| `UPENN-GBM-00002` | 442 | 442 |
| `UPENN-GBM-00004` | 900 | 900 |
| `UPENN-GBM-00006` | 1092 | 1092 |
| `UPENN-GBM-00007` | 900 | 900 |

الإجمالي: `3334` ملف DICOM و `3334` صورة PNG.

ملفات metadata:
- `metadata/upenn_gbm_series_metadata.csv`: معلومات السلاسل الطبية من TCIA.
- `metadata/converted_png_metadata.csv`: ربط كل ملف DICOM بالصورة PNG الناتجة، مع label و source.

## المتطلبات

يفضل استخدام Python 3.12 أو إصدار قريب. أنشئ بيئة افتراضية ثم ثبت الحزم الأساسية:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow torch torchvision pillow tqdm pydicom nbiatoolkit jupyter
```

ملاحظة: TensorFlow على Windows لا يستخدم CUDA مباشرة في الإصدارات الحديثة. إذا كنت تحتاج GPU مع TensorFlow، استخدم WSL2 أو TensorFlow-DirectML حسب بيئتك. أما PyTorch فيمكن تثبيت نسخة CUDA المناسبة لك من موقع PyTorch الرسمي.

## طريقة التشغيل

افتح Jupyter من جذر المشروع:

```powershell
jupyter notebook
```

ثم شغل notebooks حسب الهدف:

1. `scraping.ipynb` عند الحاجة لتحميل بيانات TCIA أو تحويل DICOM إلى PNG.
2. `VGG.ipynb` لتدريب وتقييم نموذج VGG16.
3. `ResNet50.ipynb` لتدريب ResNet50 وحفظ `tumor_model.keras`.
4. `3D U-net.ipynb` لتدريب نموذج PyTorch وحفظ `best_model.pth` ونتائج التقييم.

## إعدادات التدريب الحالية

| Notebook | الإطار | حجم الصورة | Batch size | Epochs | المخرج |
|---|---|---:|---:|---:|---|
| `VGG.ipynb` | TensorFlow/Keras | `224x224` | 32 | 10 | تقييم ومصفوفة التباس داخل notebook |
| `ResNet50.ipynb` | TensorFlow/Keras | `224x224` | 16 | 10 | `tumor_model.keras` |
| `3D U-net.ipynb` | PyTorch | `224x224` | 32 | 10 | `best_model.pth`, `training_history.png`, `confusion_matrix.png` |

## ملاحظات مهمة

- تأكد أن مجلدات البيانات موجودة بنفس البنية داخل `archive/Training` و `archive/Testing`.
- بعض الخلايا في `ResNet50.ipynb` تستخدم مسارات Windows مطلقة. إذا نقلت المشروع إلى مكان آخر، عدل `train_dir` و `test_dir` أو استخدم المسارات النسبية:

```python
train_dir = "archive/Training"
test_dir = "archive/Testing"
```

- النماذج المحفوظة وملفات الصور الناتجة قد تكون كبيرة، لذلك عند رفع المشروع إلى GitHub يفضل إضافة ملفات البيانات الكبيرة والنماذج إلى `.gitignore` إذا لم تكن مطلوبة في المستودع.

## النتائج والمخرجات

بعد التدريب والتقييم، يمكن الرجوع إلى:

- `tumor_model.keras` لاستخدام نموذج ResNet50 المدرب في التنبؤ.
- `best_model.pth` لتحميل أوزان نموذج PyTorch.
- `training_history.png` لمراجعة منحنيات loss و accuracy.
- `confusion_matrix.png` لمراجعة أداء النموذج على الفئات الأربع.

## الهدف من المشروع

الهدف هو بناء خط عمل عملي لتصنيف أورام الدماغ من صور MRI، مع تجربة أكثر من معمارية تعلم عميق ومقارنة النتائج باستخدام مقاييس مثل accuracy، classification report، و confusion matrix.
