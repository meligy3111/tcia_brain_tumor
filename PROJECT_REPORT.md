# Project Report - Brain Tumor MRI Classification

هذا التقرير يلخص المشروع حسب عناصر التقييم المطلوبة: فهم البيانات والمشكلة، تصميم النماذج، جودة التنفيذ، التحليل المقارن، مساهمة الفريق، واستراتيجية التقييم.

## 1. Data & Problem Understanding

هدف المشروع هو تصنيف صور MRI للدماغ إلى أربع فئات:

- `glioma`
- `meningioma`
- `notumor`
- `pituitary`

البيانات الأساسية منظمة داخل `archive` إلى تدريب واختبار:

| Split | glioma | meningioma | notumor | pituitary | Total |
|---|---:|---:|---:|---:|---:|
| Training | 1400 | 1400 | 1400 | 1400 | 5600 |
| Testing | 400 | 400 | 400 | 400 | 1600 |

هذا التقسيم متوازن بين الفئات، لذلك لا توجد مشكلة imbalance واضحة في مجموعة التدريب والاختبار. تم استخدام صور الاختبار كبيانات validation/test في بعض التجارب، بينما استخدم `VGG.ipynb` تقسيم validation داخلي بنسبة `20%` من بيانات التدريب بالإضافة إلى مجموعة اختبار منفصلة.

يوجد أيضًا مسار إضافي لجمع وتجهيز بيانات TCIA UPENN-GBM:

- `scraping.ipynb` يحمل metadata من TCIA.
- يتم تنزيل ملفات DICOM إلى `tcia_brain_tumor_dicom`.
- يتم تحويل DICOM إلى PNG داخل `tcia_brain_tumor_png`.
- يتم حفظ metadata في `metadata/upenn_gbm_series_metadata.csv` و `metadata/converted_png_metadata.csv`.

عدد ملفات TCIA الحالية:

| Patient | DICOM Files | PNG Files |
|---|---:|---:|
| `UPENN-GBM-00002` | 442 | 442 |
| `UPENN-GBM-00004` | 900 | 900 |
| `UPENN-GBM-00006` | 1092 | 1092 |
| `UPENN-GBM-00007` | 900 | 900 |
| Total | 3334 | 3334 |

## 2. Modeling & Architecture Design

تمت تجربة أكثر من معمارية لتقييم أثر العمق ونقل التعلم والتصميم المخصص:

| Model | File | Framework | Reason for Selection |
|---|---|---|---|
| VGG16 | `VGG.ipynb` | TensorFlow/Keras | نموذج transfer learning بسيط وواضح، مناسب كنقطة مقارنة أولى للصور الطبية. |
| ResNet50 | `ResNet50.ipynb` | TensorFlow/Keras | نموذج أعمق يستخدم skip connections، مناسب لاستخراج خصائص أكثر تعقيدًا من الصور. |
| Custom ResNet18 | `resnet18_tumor_classification (1).ipynb` | TensorFlow/Keras | نسخة أخف من ResNet50، توازن بين القدرة الحسابية والدقة. |
| BrainTumorCNN | `3D U-net.ipynb` | PyTorch | نموذج CNN مخصص للتحكم الكامل في طبقات التدريب والحفظ والتقييم. |

ملاحظة مهمة: ملف `3D U-net.ipynb` لا يحتوي على 3D U-Net فعليًا؛ النموذج الموجود فيه هو `BrainTumorCNN` ثنائي الأبعاد للتصنيف. يفضل إعادة تسمية الملف إلى اسم مثل `PyTorch_CNN.ipynb` أو تنفيذ U-Net حقيقي إذا كان مطلوبًا في rubric.

## 3. Implementation & Technical Quality

نقاط القوة:

- استخدام `ImageDataGenerator` لتجهيز الصور وaugmentation.
- استخدام transfer learning في VGG16 وResNet50.
- استخدام callbacks مثل `EarlyStopping` و `ModelCheckpoint` في بعض التجارب.
- حفظ النماذج الناتجة:
  - `tumor_model.keras`
  - `tumor_resnet18_model.keras`
  - `best_model.pth`
- حفظ أسماء الفئات في `class_names.json`.
- إنتاج رسوم ومخرجات تقييم مثل `training_history.png` و `confusion_matrix.png`.

نقاط تحتاج تحسين:

- لا يوجد `requirements.txt` لتثبيت المتطلبات بسهولة.
- بعض notebooks تحتوي على مسارات مطلقة، مثل مسارات Windows في `ResNet50.ipynb` وخلية تقييم ResNet18. الأفضل استخدام مسارات نسبية مثل `archive/Training` و `archive/Testing`.
- المشروع يعتمد على notebooks فقط، ولا يوجد سكربت موحد للتدريب أو التقييم.
- README لا يزال يحتاج تحديث دائم عند إضافة نموذج جديد مثل ResNet18.

## 4. Experimental & Comparative Analysis

جدول المقارنة الحالي حسب المخرجات الموجودة داخل notebooks:

| Model | Epochs | Best/Final Validation Accuracy | Test Accuracy | Macro F1 | Notes |
|---|---:|---:|---:|---:|---|
| VGG16 | 5 | 91.70% | 83.31% | 0.83 | أداء جيد، لكنه يخلط بعض حالات glioma مع الفئات الأخرى. |
| ResNet50 | 10 | 75.25% | غير موثوق حاليًا | 0.23 في التقرير الحالي | تقرير التصنيف غير موثوق غالبًا بسبب عدم ضبط `shuffle=False` في generator الاختبار. |
| Custom ResNet18 | 10 | 86.50% | 86.00% | 0.86 | أفضل نتيجة موثقة حاليًا في المشروع. |
| BrainTumorCNN / PyTorch | 10 | غير موثق في مخرجات notebook الحالية | غير موثق | غير موثق | توجد آلية حفظ وتقييم، لكن النتيجة النهائية غير ظاهرة في مخرجات notebook الحالية. |

الاستنتاج الحالي:

أفضل نموذج موثق حتى الآن هو `Custom ResNet18` بدقة اختبار تقريبية `86%` و `macro F1 = 0.86`. نموذج VGG16 قريب منه لكنه أقل في test accuracy. نتيجة ResNet50 تحتاج إعادة تقييم لأن مخرجات `classification_report` لا تتوافق مع `val_accuracy` أثناء التدريب.

## 5. Evaluation Metrics & Validation Strategy

المقاييس المستخدمة:

- Accuracy
- Loss
- Confusion Matrix
- Precision
- Recall
- F1-score
- Macro average
- Weighted average

الاستراتيجية الحالية:

- بيانات التدريب: `archive/Training`.
- بيانات الاختبار: `archive/Testing`.
- في VGG16 يوجد validation split بنسبة `20%` من التدريب، ثم تقييم نهائي على الاختبار.
- في ResNet50 وResNet18 تم استخدام `archive/Testing` كـ validation/test.

تحسين مهم مطلوب:

في أي تقييم يستخدم `flow_from_directory` يجب ضبط:

```python
shuffle=False
```

وذلك حتى تتطابق `y_true = generator.classes` مع ترتيب التنبؤات. هذا مضبوط في ResNet18، لكنه غير مضبوط في `ResNet50.ipynb`، لذلك تقرير ResNet50 النهائي يحتاج إعادة تشغيل بعد تعديل generator.

صيغة تقييم موحدة مقترحة لكل النماذج:

```python
test_data = test_datagen.flow_from_directory(
    "archive/Testing",
    target_size=(224, 224),
    batch_size=16,
    class_mode="categorical",
    shuffle=False
)

pred = model.predict(test_data)
y_pred = pred.argmax(axis=1)
y_true = test_data.classes

print(confusion_matrix(y_true, y_pred))
print(classification_report(y_true, y_pred, target_names=list(test_data.class_indices.keys())))
```

## 6. Teamwork & Individual Contribution

هذا القسم مطلوب في rubric، لكنه غير موثق حاليًا داخل ملفات المشروع. يمكن استخدام الجدول التالي وتعديله بأسماء الفريق الفعلية:

| Team Member | Contribution |
|---|---|
| Member 1 | Data collection, dataset organization, and problem definition. |
| Member 2 | VGG16 model implementation and evaluation. |
| Member 3 | ResNet50 model implementation and experiment tracking. |
| Member 4 | ResNet18 model implementation and model checkpointing. |
| Member 5 | PyTorch CNN implementation, training loop, and saved outputs. |
| Member 6 | Documentation, comparative analysis, README, and final presentation. |

إذا كان عدد أعضاء الفريق أقل من 6، يمكن دمج الأدوار أو حذف الصفوف غير المستخدمة.

## 7. Individual Understanding

لإظهار الفهم الفردي أثناء العرض أو المناقشة، يجب أن يستطيع كل عضو شرح:

- لماذا تم اختيار النموذج الذي عمل عليه.
- كيف تم تجهيز البيانات وتقسيمها.
- معنى confusion matrix و precision و recall و F1-score.
- الفرق بين validation accuracy و test accuracy.
- لماذا يجب استخدام `shuffle=False` عند استخراج تقرير التصنيف.
- نقاط القوة والضعف في النموذج الذي نفذه.

## 8. Rubric Coverage Summary

| Rubric Item | Current Status | Suggested Mark |
|---|---|---:|
| Data & Problem Understanding | جيد، ويحتاج شرح طبي ومصدر dataset بشكل أوضح في العرض | 2.5 / 3 |
| Modeling & Architecture Design | قوي بسبب تعدد النماذج ووجود transfer learning وResNet18 | 4 / 5 |
| Implementation & Technical Quality | جيد، لكن يحتاج requirements ومسارات نسبية وتنظيف notebooks | 1.5 / 2 |
| Experimental & Comparative Analysis | تحسن بوجود هذا التقرير، ويحتاج إعادة تقييم ResNet50 وتوثيق PyTorch | 1.5 / 2 |
| Teamwork & Individual Contribution | أصبح موثقًا كقالب، ويحتاج أسماء الفريق الفعلية | 1.5 / 2 |
| Evaluation Metrics & Validation Strategy | جيد، لكن يحتاج توحيد التقييم وإصلاح ResNet50 | 0.75 / 1 |
| Individual Understanding | يعتمد على العرض والمناقشة | 4 / 5 |

التقدير الحالي بعد إضافة التقرير: حوالي `15.75 / 20` إلى `17 / 20` إذا تم تعديل أسماء الفريق وتحديث ResNet50 وإعادة توثيق نتائج PyTorch.

## 9. Recommended Next Fixes

1. تعديل `ResNet50.ipynb` بإضافة `shuffle=False` إلى `val_data`.
2. إعادة تشغيل تقييم ResNet50 وتحديث جدول المقارنة.
3. تشغيل خلايا التقييم النهائية في `3D U-net.ipynb` وحفظ أفضل accuracy و classification report.
4. إضافة `requirements.txt`.
5. استبدال `Member 1..6` بأسماء أعضاء الفريق الفعلية.
6. إعادة تسمية `3D U-net.ipynb` أو تنفيذ U-Net حقيقي إذا كان مطلوبًا.
