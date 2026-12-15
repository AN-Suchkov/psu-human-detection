# Дополнительные эксперименты HERIDAL

Модель выбрана по полным validation-снимкам; test не использовался для выбора.

| Вариант | Validation AP50 | Validation P | Validation R |
|---|---:|---:|---:|
| heridal_01 | 0.895566 | 0.746032 | 0.921569 |
| heridal_02_rotation | 0.771380 | 0.728814 | 0.843137 |
| heridal_03_resolution | 0.777088 | 0.732143 | 0.803922 |
| heridal_04_frozen_backbone | 0.937906 | 0.777778 | 0.960784 |

Выбран: heridal_04_frozen_backbone. Суммарный бюджет обучения: 141.78/180 минут.
Полный test: AP50=0.626877; P=0.778226; R=0.572700; F2=0.604637.
TP=193; FP=55; FN=144; confidence=0.4268493056297302.
Статус: цель качества не достигнута.

Это прежний исторический test, а не новая независимая внешняя выборка.
Исходный переносимый ZIP сохранён без изменений.
Показ выбранных весов: .venv-win/Scripts/python.exe demo_image.py --run runs/heridal/heridal_04_frozen_backbone
