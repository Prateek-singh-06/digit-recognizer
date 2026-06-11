import tkinter as tk
from tkinter import messagebox
import numpy as np
from model import forward_prop, get_predictions
from save_weights import load_model_weights

class DigitClassifierGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Handwritten Digit Classifier")
        self.root.configure(bg="#121212")  # Deep black/dark background
        self.root.resizable(False, False)

        # 1. Load weights
        try:
            self.W1, self.b1, self.W2, self.b2 = load_model_weights()
            self.hidden_size = self.W1.shape[0]
            print(f"Loaded weights successfully! Hidden layer size: {self.hidden_size}")
        except FileNotFoundError:
            messagebox.showerror(
                "Weights Missing",
                "Could not find saved weights in the 'weights/' folder.\n"
                "Please run 'train.py' first to train the model and save the weights."
            )
            self.root.destroy()
            return

        # 2. Dimensions & State
        self.cell_size = 20  # Size of each cell on the canvas
        self.grid_array = np.zeros((28, 28))  # Represents the 28x28 grayscale image
        self.last_x = None
        self.last_y = None

        # 3. Main layout frame (Side-by-Side)
        self.main_frame = tk.Frame(self.root, bg="#121212")
        self.main_frame.pack(padx=20, pady=20)

        # 4. Left Frame (Canvas)
        self.left_frame = tk.Frame(self.main_frame, bg="#121212")
        self.left_frame.pack(side="left", padx=10)

        self.canvas = tk.Canvas(
            self.left_frame,
            width=28 * self.cell_size,
            height=28 * self.cell_size,
            bg="#000000",
            highlightthickness=2,
            highlightbackground="#374151"
        )
        self.canvas.pack()

        # Bind mouse events to drawing (including interpolation)
        self.canvas.bind("<B1-Motion>", self.draw)
        self.canvas.bind("<Button-1>", self.start_drawing)
        self.canvas.bind("<ButtonRelease-1>", self.stop_drawing)

        # 5. Right Frame (Controls & Outputs)
        self.right_frame = tk.Frame(self.main_frame, bg="#121212", width=300)
        self.right_frame.pack(side="right", padx=30, fill="both", expand=True)

        # Title Label
        self.title_label = tk.Label(
            self.right_frame,
            text="Draw a Digit (0-9)\non the left canvas",
            font=("Helvetica", 16, "bold"),
            fg="#F3F4F6",
            bg="#121212",
            justify="center"
        )
        self.title_label.pack(pady=(20, 40))

        # Output Prediction Label
        self.result_label = tk.Label(
            self.right_frame,
            text="Prediction: None",
            font=("Helvetica", 22, "bold"),
            fg="#10B981",  # Vibrant green
            bg="#121212"
        )
        self.result_label.pack(pady=10)

        # Confidence Label
        self.confidence_label = tk.Label(
            self.right_frame,
            text="Confidence: 0.0%",
            font=("Helvetica", 14),
            fg="#9CA3AF",
            bg="#121212"
        )
        self.confidence_label.pack(pady=10)

        # Buttons Frame (Vertical layout on the right)
        self.buttons_container = tk.Frame(self.right_frame, bg="#121212")
        self.buttons_container.pack(pady=(40, 20))

        # Predict Button (Styled in Indigo/Purple)
        self.predict_btn = tk.Button(
            self.buttons_container,
            text="Predict",
            font=("Helvetica", 12, "bold"),
            fg="#FFFFFF",
            bg="#4F46E5",
            activebackground="#4338CA",
            activeforeground="#FFFFFF",
            relief="flat",
            width=18,
            pady=10,
            cursor="hand2",
            command=self.predict
        )
        self.predict_btn.pack(pady=10)

        # Clear Button (Styled in Red)
        self.clear_btn = tk.Button(
            self.buttons_container,
            text="Clear Canvas",
            font=("Helvetica", 12, "bold"),
            fg="#FFFFFF",
            bg="#EF4444",
            activebackground="#DC2626",
            activeforeground="#FFFFFF",
            relief="flat",
            width=18,
            pady=10,
            cursor="hand2",
            command=self.clear
        )
        self.clear_btn.pack(pady=10)

    def start_drawing(self, event):
        self.last_x = event.x
        self.last_y = event.y
        self.draw_point(event.x, event.y)

    def stop_drawing(self, event):
        self.last_x = None
        self.last_y = None

    def draw(self, event):
        if self.last_x is not None and self.last_y is not None:
            # Line interpolation: draw intermediate points if the user drags the mouse fast
            dist = np.sqrt((event.x - self.last_x)**2 + (event.y - self.last_y)**2)
            steps = int(dist // 2) + 1
            for i in range(steps):
                t = i / steps
                x = self.last_x + t * (event.x - self.last_x)
                y = self.last_y + t * (event.y - self.last_y)
                self.draw_point(x, y)
        else:
            self.draw_point(event.x, event.y)

        self.last_x = event.x
        self.last_y = event.y

    def draw_point(self, x, y):
        col = int(x // self.cell_size)
        row = int(y // self.cell_size)

        if 0 <= row < 28 and 0 <= col < 28:
            # Outer boundary brush padding
            for dr in [-1, 0, 1]:
                for dc in [-1, 0, 1]:
                    r = row + dr
                    c = col + dc
                    if 0 <= r < 28 and 0 <= c < 28:
                        dist = np.sqrt(dr**2 + dc**2)
                        intensity = max(0.0, 1.0 - dist * 0.45)
                        self.grid_array[r, c] = min(1.0, self.grid_array[r, c] + intensity)

                        x1 = c * self.cell_size
                        y1 = r * self.cell_size
                        x2 = x1 + self.cell_size
                        y2 = y1 + self.cell_size
                        
                        gray_val = int(self.grid_array[r, c] * 255)
                        color_hex = f"#{gray_val:02x}{gray_val:02x}{gray_val:02x}"
                        self.canvas.create_rectangle(x1, y1, x2, y2, fill=color_hex, outline="")

    def center_digit(self, grid):
        # Find active rows and cols (pixels with brightness > 0.05)
        rows = np.any(grid > 0.05, axis=1)
        cols = np.any(grid > 0.05, axis=0)
        if not np.any(rows) or not np.any(cols):
            return grid  # Return empty grid if nothing is drawn

        ymin, ymax = np.where(rows)[0][[0, -1]]
        xmin, xmax = np.where(cols)[0][[0, -1]]

        # Center of the current drawing's bounding box
        cy = (ymin + ymax) // 2
        cx = (xmin + xmax) // 2

        # Shift to place center of bounding box at row 14, col 14 (exact center of 28x28 grid)
        shift_y = 14 - cy
        shift_x = 14 - cx

        # Perform translation shift using np.roll
        centered = np.roll(grid, shift_y, axis=0)
        centered = np.roll(centered, shift_x, axis=1)

        # Clear out wrapped-around pixels from np.roll
        if shift_y > 0:
            centered[:shift_y, :] = 0
        elif shift_y < 0:
            centered[shift_y:, :] = 0

        if shift_x > 0:
            centered[:, :shift_x] = 0
        elif shift_x < 0:
            centered[:, shift_x:] = 0

        return centered

    def redraw_canvas(self):
        # Clear visual canvas and redraw from the current state of self.grid_array
        self.canvas.delete("all")
        for r in range(28):
            for c in range(28):
                if self.grid_array[r, c] > 0.05:
                    x1 = c * self.cell_size
                    y1 = r * self.cell_size
                    x2 = x1 + self.cell_size
                    y2 = y1 + self.cell_size
                    
                    gray_val = int(self.grid_array[r, c] * 255)
                    color_hex = f"#{gray_val:02x}{gray_val:02x}{gray_val:02x}"
                    self.canvas.create_rectangle(x1, y1, x2, y2, fill=color_hex, outline="")

    def predict(self):
        # 1. Bounding-box centering (crucial for matching MNIST layout)
        self.grid_array = self.center_digit(self.grid_array)
        
        # 2. Redraw the canvas visually so the user sees the centering action
        self.redraw_canvas()

        # 3. Model feed & predict
        X = self.grid_array.reshape(784, 1)
        _, _, _, A2 = forward_prop(self.W1, self.b1, self.W2, self.b2, X)
        prediction = get_predictions(A2)[0]
        confidence = A2[prediction, 0] * 100

        self.result_label.config(text=f"Prediction: {prediction}")
        self.confidence_label.config(text=f"Confidence: {confidence:.2f}%")

    def clear(self):
        self.grid_array = np.zeros((28, 28))
        self.canvas.delete("all")
        self.result_label.config(text="Prediction: None")
        self.confidence_label.config(text="Confidence: 0.0%")
        self.last_x = None
        self.last_y = None

if __name__ == "__main__":
    root = tk.Tk()
    app = DigitClassifierGUI(root)
    root.mainloop()
