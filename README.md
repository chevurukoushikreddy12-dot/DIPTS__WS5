# DIPTS__WS5

# EXPERIMENT: RUSSIAN LICENSE PLATE DETECTION AND BLURRING USING OPENCV

**Name:** CHEVURU KOUSHIK
**Register Number:** 212225240028
**Date:** 06-12-2026

## 1. Aim
To detect Russian vehicle license plates using Haar Cascade Classifier and blur the detected license plate regions using OpenCV.

## 2. Technologies Used
- Python
- OpenCV
- NumPy
- Matplotlib
- Haar Cascade Classifier

## 3. Libraries Used
- `cv2` – Image processing and license plate detection.
- `numpy` – Image region extraction and manipulation.
- `matplotlib.pyplot` – Displaying images.

## 4. Procedure

1. Import the required Python libraries.
2. Read the car image using `cv2.imread()`.
3. Display the original image using Matplotlib.
4. Load the Haar Cascade XML file for Russian license plate detection.
5. Convert the input image into grayscale.
6. Detect license plates using `detectMultiScale()`.
7. Draw rectangles around the detected license plates.
8. Extract the license plate region using NumPy slicing (ROI).
9. Apply Median Blur using `cv2.medianBlur()`.
10. Replace the original license plate region with the blurred region.
11. Display and compare the original and blurred images.

## PYTHON PROGRAMMING:
## Code:
~~~
# %% Import Libraries
import cv2
import numpy as np
import matplotlib.pyplot as plt


# %% Read the Image
img = cv2.imread(r"C:\Users\acer\Downloads\WhatsApp Image 2026-12-04 at 16.21.58.jpeg")

if img is None:
    raise FileNotFoundError("Image not found. Check the image path.")


# %% Display Function
def display(img):
    plt.figure(figsize=(12, 8))
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title("Image")
    plt.axis("off")
    plt.show()


# %% Display Original Image
display(img)


# %% Load Haar Cascade Classifier
plate_cascade = cv2.CascadeClassifier(
    r"C:\Users\acer\Downloads\file.xml"
)

if plate_cascade.empty():
    raise FileNotFoundError("Haar Cascade XML file not found.")


# %% Detect License Plate
def detect_plate(img):
    img_copy = img.copy()

    gray = cv2.cvtColor(img_copy, cv2.COLOR_BGR2GRAY)

    plate_rects = plate_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    for (x, y, w, h) in plate_rects:
        cv2.rectangle(
            img_copy,
            (x, y),
            (x + w, y + h),
            (0, 0, 255),
            3
        )

    return img_copy


# %% Display Detected License Plate
detected = detect_plate(img)
display(detected)


# %% Detect and Blur License Plate
def detect_and_blur_plate(img):
    img_copy = img.copy()

    gray = cv2.cvtColor(img_copy, cv2.COLOR_BGR2GRAY)

    plate_rects = plate_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    for (x, y, w, h) in plate_rects:

        # Extract License Plate Region
        roi = img_copy[y:y+h, x:x+w]

        # Apply Median Blur
        blurred_roi = cv2.medianBlur(roi, 15)

        # Replace Original Region with Blurred Region
        img_copy[y:y+h, x:x+w] = blurred_roi

    return img_copy


# %% Display Final Blurred Image
result = detect_and_blur_plate(img)

display(result)


# %% Compare Original and Blurred Images
plt.figure(figsize=(14, 6))

plt.subplot(1, 2, 1)
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
plt.title("License Plate Blurred")
plt.axis("off")

plt.tight_layout()
plt.show()
~~~
## OUTPUT:
<img width="1166" height="677" alt="image" src="https://github.com/user-attachments/assets/c2f5e68c-6731-42b9-8ace-0cdd56749a7d" />

<img width="1172" height="677" alt="image" src="https://github.com/user-attachments/assets/4a2f5ed4-0ac4-4571-9d0f-767560306bdc" />

<img width="1167" height="666" alt="image" src="https://github.com/user-attachments/assets/5c97f761-a3fa-4431-914d-bd1c08ed0a75" />

<img width="1257" height="367" alt="image" src="https://github.com/user-attachments/assets/27f4973e-cd8d-4d3d-922a-facda6d080c2" />

## 5. Functions Used

| Function | Description |
|---|---|
| `cv2.imread()` | Reads the input image. |
| `cv2.cvtColor()` | Converts image color space. |
| `detectMultiScale()` | Detects license plates. |
| `cv2.rectangle()` | Draws rectangles around detected plates. |
| `cv2.medianBlur()` | Applies blur to license plates. |
| `plt.imshow()` | Displays images. |

## 6. Result

The Russian license plate detection and blurring experiment was successfully performed using OpenCV and Haar Cascade Classifier. The detected license plate regions were extracted and blurred using Median Blur.

## 7. Conclusion

This experiment demonstrates how Haar Cascade Classifiers can be used for object detection and how image processing techniques can protect sensitive information by blurring vehicle license plates.

**Submitted By:**  
CHEVURU KOUSHIK
**Register Number:** 212225240028
