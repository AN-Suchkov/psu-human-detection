# Сторонние материалы

## HERIDAL

Исходный датасет: Božić-Štulić, Marušić, Gotovac (2019). Преобразование в VOC: Pasi Pyrrö (2021), «HERIDAL dataset in keras-retinanet PASCAL VOC format».
Источник: https://zenodo.org/records/5662351 . Лицензия: Creative Commons Attribution 3.0 Unported, https://creativecommons.org/licenses/by/3.0/ .

В полном комплекте используются 101 исходный тестовый снимок и разметка VOC XML. На изображениях результатов добавлены рамки и подписи предсказаний детектора. Авторы датасета не заявляются участниками разработки данного проекта.

## Ultralytics YOLO

https://github.com/ultralytics/ultralytics . Лицензия AGPL-3.0: https://github.com/ultralytics/ultralytics/blob/main/LICENSE . Основная модель проекта — YOLO11s, дообученная на HERIDAL; исходная предобученная модель — YOLO11s COCO.

## Базовая модель для сравнения

YOLOv9t VisDrone: https://huggingface.co/dronefreak/visdrone-yolov9t . В репозитории приведены результаты её оценки на HERIDAL для сравнения с дообученной моделью. Веса этой базовой модели не включены.

## Автономное приложение

Приложение Windows в архиве релиза использует сторонние компоненты, в том числе Python, PyTorch, OpenCV, NumPy и Ultralytics. Оригинальные тексты лицензий поставляются вместе с приложением в папке CV/HERIDAL_Demo_v2/LICENSES и в составе его библиотек.
