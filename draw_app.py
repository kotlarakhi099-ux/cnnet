import tkinter as tk
import numpy as np
import tensorflow as tf

from PIL import Image, ImageDraw

# Load trained model
model = tf.keras.models.load_model("digit_model.keras")

# Main window
root = tk.Tk()
root.title("Handwritten Digit Recognizer")
root.geometry("400x500")
root.resizable(False, False)

# Drawing area
canvas_size = 280

canvas = tk.Canvas(
    root,
    width=canvas_size,
    height=canvas_size,
    bg="black",
    cursor="cross"
)

canvas.pack(pady=20)

# Create image for storing drawing
image = Image.new("L", (280, 280), 0)
draw = ImageDraw.Draw(image)

# Draw digit using mouse
def paint(event):

    x, y = event.x, event.y

    radius = 9

    canvas.create_oval(
        x-radius, y-radius,
        x+radius, y+radius,
        fill="white",
        outline="white"
    )

    draw.ellipse(
        (x-radius, y-radius,
         x+radius, y+radius),
        fill=255
    )

    # Connect strokes smoothly
    if hasattr(paint, "last_position"):
        draw.line(
            (paint.last_position, (x, y)),
            fill=255,
            width=18
        )

        canvas.create_line(
            paint.last_position[0],
            paint.last_position[1],
            x, y,
            fill="white",
            width=18,
            capstyle=tk.ROUND
        )

    paint.last_position = (x, y)


def stop_paint(event):
    if hasattr(paint, "last_position"):
        del paint.last_position


canvas.bind("<B1-Motion>", paint)
canvas.bind("<ButtonRelease-1>", stop_paint)


# Preprocess image
def preprocess():

    img = image.copy()

    # Find digit boundaries
    bbox = img.getbbox()

    if bbox is None:
        return None

    img = img.crop(bbox)

    # Resize while maintaining aspect ratio
    img.thumbnail((20, 20), Image.Resampling.LANCZOS)

    # Place digit in 28x28 image
    new_img = Image.new("L", (28, 28), 0)

    x = (28 - img.width) // 2
    y = (28 - img.height) // 2

    new_img.paste(img, (x, y))

    # Convert to NumPy array
    arr = np.array(new_img, dtype=np.float32)

    arr = arr / 255.0

    return arr.reshape(1, 28, 28)


# Predict digit
def predict_digit():

    processed = preprocess()

    if processed is None:
        result_label.config(text="Please draw a digit!")
        return

    prediction = model.predict(processed, verbose=0)

    digit = np.argmax(prediction)

    confidence = np.max(prediction) * 100

    result_label.config(
        text=f"Predicted Digit: {digit}\nConfidence: {confidence:.2f}%"
    )


# Clear drawing area
def clear_canvas():

    global image, draw

    canvas.delete("all")

    image = Image.new("L", (280, 280), 0)
    draw = ImageDraw.Draw(image)

    if hasattr(paint, "last_position"):
        del paint.last_position

    result_label.config(text="Draw a digit!")


# Buttons
predict_button = tk.Button(
    root,
    text="Predict",
    command=predict_digit,
    font=("Arial", 14)
)

predict_button.pack(pady=8)

clear_button = tk.Button(
    root,
    text="Clear",
    command=clear_canvas,
    font=("Arial", 14)
)

clear_button.pack(pady=5)

result_label = tk.Label(
    root,
    text="Draw a digit!",
    font=("Arial", 16, "bold")
)

result_label.pack(pady=15)

# Start application
root.mainloop()