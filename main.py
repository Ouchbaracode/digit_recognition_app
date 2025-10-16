import flet as ft
from PIL import Image, ImageOps
import numpy as np
import pickle
import io
import base64
from typing import Optional, Tuple
import asyncio
from dataclasses import dataclass
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn import datasets
import os


@dataclass
class PredictionResult:
    """Data class for prediction results"""
    digit: int
    confidence: float
    probabilities: np.ndarray


class DigitRecognizerApp:
    """Main application class for digit recognition"""
    
    def __init__(self, page: ft.Page):
        self.page = page
        self.setup_page()
        
        # State variables
        self.current_image: Optional[Image.Image] = None
        self.processed_image: Optional[np.ndarray] = None
        self.image_control: Optional[ft.Image] = None
        self.processed_image_control: Optional[ft.Image] = None
        self.predict_button: Optional[ft.ElevatedButton] = None
        self.result_container: Optional[ft.Container] = None
        self.probability_bars: list = []
        
        # Initialize ML model
        self.model: Optional[KNeighborsClassifier] = None
        self.scaler: Optional[MinMaxScaler] = None
        self.initialize_model()
        
        # File picker
        self.file_picker = ft.FilePicker(
            on_result=self.on_file_picked
        )
        self.page.overlay.append(self.file_picker)
        
    def setup_page(self):
        """Configure page settings"""
        self.page.title = "Digit Recognition AI"
        self.page.window.width = 400
        self.page.window.height = 780
        self.page.window.resizable = False
        self.page.theme_mode = ft.ThemeMode.DARK
        self.page.bgcolor = "#1a1a2e"
        self.page.padding = 0
        self.page.scroll = ft.ScrollMode.AUTO
        
    def initialize_model(self):
        """Initialize or train KNN model and scaler"""
        model_path = "knn_digit_model.pkl"
        scaler_path = "scaler.pkl"
        
        try:
            # Try loading existing model
            if os.path.exists(model_path) and os.path.exists(scaler_path):
                with open(model_path, 'rb') as f:
                    self.model = pickle.load(f)
                with open(scaler_path, 'rb') as f:
                    self.scaler = pickle.load(f)
                self.show_snackbar("Model loaded successfully", "success")
            else:
                # Train new model if files don't exist
                self.train_and_save_model(model_path, scaler_path)
        except Exception as e:
            # Train new model if loading fails
            self.train_and_save_model(model_path, scaler_path)
            
    def train_and_save_model(self, model_path: str, scaler_path: str):
        """Train KNN model on sklearn digits dataset"""
        try:
            # Load dataset
            digits = datasets.load_digits()
            X, y = digits.data, digits.target
            
            # Create and fit scaler (0-16 range)
            self.scaler = MinMaxScaler(feature_range=(0, 16))
            X_scaled = self.scaler.fit_transform(X)
            
            # Train KNN model
            self.model = KNeighborsClassifier(n_neighbors=5)
            self.model.fit(X_scaled, y)
            
            # Save model and scaler
            with open(model_path, 'wb') as f:
                pickle.dump(self.model, f)
            with open(scaler_path, 'wb') as f:
                pickle.dump(self.scaler, f)
                
            self.show_snackbar("Model trained and saved successfully", "success")
        except Exception as e:
            self.show_snackbar(f"Error training model: {str(e)}", "error")
            
    def create_gradient_container(self, content: ft.Control, height: int, 
                                 colors: list = None) -> ft.Container:
        """Create container with gradient background"""
        if colors is None:
            colors = ["#667eea", "#764ba2"]
            
        return ft.Container(
            content=content,
            height=height,
            width=400,
            gradient=ft.LinearGradient(
                begin=ft.alignment.top_left,
                end=ft.alignment.bottom_right,
                colors=colors
            ),
            border_radius=15,
            padding=15,
            animate_opacity=300,
            animate_scale=300,
        )
        
    def create_header(self) -> ft.Container:
        """Create header section"""
        return self.create_gradient_container(
            ft.Column([
                ft.Row([
                    ft.Icon(ft.Icons.SMART_TOY, size=32, color=ft.Colors.WHITE),
                    ft.Text(
                        "Digit Recognition AI",
                        size=24,
                        weight=ft.FontWeight.BOLD,
                        color=ft.Colors.WHITE
                    ),
                ], alignment=ft.MainAxisAlignment.CENTER),
                ft.Text(
                    "Powered by KNN Machine Learning",
                    size=12,
                    color=ft.Colors.WHITE70,
                    text_align=ft.TextAlign.CENTER
                ),
            ], alignment=ft.MainAxisAlignment.CENTER, spacing=5),
            height=80
        )
        
    def create_input_section(self) -> ft.Container:
        """Create image input section"""
        camera_button = ft.ElevatedButton(
            content=ft.Column([
                ft.Icon(ft.Icons.CAMERA_ALT, size=40),
                ft.Text("Take Photo", size=14)
            ], alignment=ft.MainAxisAlignment.CENTER, spacing=5),
            on_click=self.take_photo,
            width=170,
            height=80,
            style=ft.ButtonStyle(
                shape=ft.RoundedRectangleBorder(radius=15),
                elevation=5,
                animation_duration=200,
                bgcolor={
                    ft.ControlState.DEFAULT: "#2d3561",
                    ft.ControlState.HOVERED: "#3d4571",
                },
            )
        )
        
        upload_button = ft.ElevatedButton(
            content=ft.Column([
                ft.Icon(ft.Icons.FOLDER_OPEN, size=40),
                ft.Text("Upload Image", size=14)
            ], alignment=ft.MainAxisAlignment.CENTER, spacing=5),
            on_click=self.upload_image,
            width=170,
            height=80,
            style=ft.ButtonStyle(
                shape=ft.RoundedRectangleBorder(radius=15),
                elevation=5,
                animation_duration=200,
                bgcolor={
                    ft.ControlState.DEFAULT: "#2d3561",
                    ft.ControlState.HOVERED: "#3d4571",
                },
            )
        )
        
        return ft.Container(
            content=ft.Column([
                ft.Text("Choose Input Method", size=16, weight=ft.FontWeight.W_500),
                ft.Row(
                    [camera_button, upload_button],
                    alignment=ft.MainAxisAlignment.SPACE_EVENLY,
                    spacing=20
                )
            ], alignment=ft.MainAxisAlignment.CENTER, spacing=15),
            height=140,
            padding=20,
        )
        
    def create_preview_section(self) -> ft.Container:
        """Create image preview section"""
        # Original image container
        self.image_control = ft.Image(
            width=150,
            height=150,
            fit=ft.ImageFit.CONTAIN,
            border_radius=15,
        )
        
        original_container = ft.Container(
            content=ft.Column([
                ft.Text("Original", size=14, weight=ft.FontWeight.W_500),
                ft.Container(
                    content=self.image_control,
                    width=150,
                    height=150,
                    bgcolor="#2d3561",
                    border_radius=15,
                    alignment=ft.alignment.center,
                )
            ], horizontal_alignment=ft.CrossAxisAlignment.CENTER, spacing=10),
        )
        
        # Processed image container
        self.processed_image_control = ft.Image(
            width=150,
            height=150,
            fit=ft.ImageFit.CONTAIN,
            border_radius=15,
        )
        
        processed_container = ft.Container(
            content=ft.Column([
                ft.Text("8x8 Grayscale", size=14, weight=ft.FontWeight.W_500),
                ft.Container(
                    content=self.processed_image_control,
                    width=150,
                    height=150,
                    bgcolor="#2d3561",
                    border_radius=15,
                    alignment=ft.alignment.center,
                )
            ], horizontal_alignment=ft.CrossAxisAlignment.CENTER, spacing=10),
        )
        
        return ft.Container(
            content=ft.Row(
                [original_container, processed_container],
                alignment=ft.MainAxisAlignment.SPACE_EVENLY
            ),
            height=200,
            padding=20,
        )
        
    def create_prediction_section(self) -> ft.Container:
        """Create prediction results section"""
        self.result_container = ft.Container(
            content=ft.Column([
                ft.Text("Ready to predict", size=16, weight=ft.FontWeight.W_500),
                ft.Icon(ft.Icons.PSYCHOLOGY, size=60, color="#667eea"),
            ], horizontal_alignment=ft.CrossAxisAlignment.CENTER, spacing=10),
            height=150,
            alignment=ft.alignment.center,
            animate_opacity=300,
            animate_scale=300,
        )
        
        return self.result_container
        
    def create_probability_bars(self) -> ft.Container:
        """Create probability visualization bars"""
        self.probability_bars = []
        bars_column = ft.Column(spacing=5)
        
        for i in range(10):
            bar_container = ft.Container(
                height=20,
                width=0,
                bgcolor="#667eea",
                border_radius=5,
            )
            
            bar_row = ft.Row([
                ft.Text(f"{i}:", size=12, width=20),
                bar_container,
                ft.Text("0%", size=12, width=40),
            ], spacing=10)
            
            self.probability_bars.append((bar_container, bar_row.controls[2]))
            bars_column.controls.append(bar_row)
            
        return ft.Container(
            content=bars_column,
            padding=20,
            height=250,
            visible=False,
        )
        
    def create_action_buttons(self) -> ft.Container:
        """Create action buttons section"""
        self.predict_button = ft.ElevatedButton(
            text="Predict Digit",
            icon=ft.Icons.SEARCH,
            on_click=self.predict_digit,
            width=350,
            height=50,
            disabled=True,
            style=ft.ButtonStyle(
                shape=ft.RoundedRectangleBorder(radius=25),
                bgcolor={
                    ft.ControlState.DEFAULT: "#667eea",
                    ft.ControlState.DISABLED: "#3d3d56",
                    ft.ControlState.HOVERED: "#764ba2",
                },
            )
        )
        
        clear_button = ft.ElevatedButton(
            text="Clear",
            icon=ft.Icons.CLEAR,
            on_click=self.clear_all,
            width=350,
            height=40,
            style=ft.ButtonStyle(
                shape=ft.RoundedRectangleBorder(radius=20),
                bgcolor="#3d3d56",
            )
        )
        
        info_button = ft.IconButton(
            icon=ft.Icons.INFO_OUTLINE,
            on_click=self.show_info_dialog,
            icon_size=30,
            tooltip="How it works",
        )
        
        return ft.Container(
            content=ft.Column([
                self.predict_button,
                ft.Row([clear_button, info_button], 
                      alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
            ], spacing=10),
            padding=20,
        )
        
    def take_photo(self, e):
        """Handle camera capture (using file picker as fallback)"""
        self.show_snackbar("Camera feature: Using file picker as fallback", "info")
        self.upload_image(e)
        
    def upload_image(self, e):
        """Handle image upload"""
        self.file_picker.pick_files(
            allowed_extensions=["png", "jpg", "jpeg", "bmp"],
            allow_multiple=False
        )
        
    async def on_file_picked(self, e: ft.FilePickerResultEvent):
        """Process picked file"""
        if e.files and len(e.files) > 0:
            try:
                file_path = e.files[0].path
                
                # Load and display image
                self.current_image = Image.open(file_path)
                
                # Convert to RGB if necessary
                if self.current_image.mode != 'RGB':
                    self.current_image = self.current_image.convert('RGB')
                
                # Update UI
                await self.update_image_displays()
                
                # Enable predict button
                self.predict_button.disabled = False
                self.page.update()
                
                self.show_snackbar("Image loaded successfully", "success")
                
            except Exception as e:
                self.show_snackbar(f"Error loading image: {str(e)}", "error")
                
    async def update_image_displays(self):
        """Update image preview displays"""
        if self.current_image:
            # Display original image
            img_buffer = io.BytesIO()
            self.current_image.save(img_buffer, format='PNG')
            img_str = base64.b64encode(img_buffer.getvalue()).decode()
            self.image_control.src_base64 = img_str
            
            # Process and display 8x8 grayscale
            processed = self.preprocess_image(self.current_image)
            self.processed_image = processed
            
            # Convert processed image back to displayable format (scale up for visibility)
            processed_display = Image.fromarray((processed.reshape(8, 8) * 255 / 16).astype(np.uint8))
            processed_display = processed_display.resize((150, 150), Image.Resampling.NEAREST)
            
            proc_buffer = io.BytesIO()
            processed_display.save(proc_buffer, format='PNG')
            proc_str = base64.b64encode(proc_buffer.getvalue()).decode()
            self.processed_image_control.src_base64 = proc_str
            
            self.page.update()
            
    def preprocess_image(self, image: Image.Image) -> np.ndarray:
        """Preprocess image for digit recognition"""
        # Convert to grayscale
        gray = image.convert('L')
        
        # Resize to 8x8
        resized = gray.resize((8, 8), Image.Resampling.LANCZOS)
        
        # Invert colors (white on black to black on white)
        inverted = ImageOps.invert(resized)
        
        # Convert to numpy array
        img_array = np.array(inverted)
        
        # Normalize to 0-16 range (like sklearn digits dataset)
        img_array = (img_array / 255.0) * 16
        
        # Flatten for model input
        return img_array.flatten()
        
    async def predict_digit(self, e):
        """Perform digit prediction"""
        if self.processed_image is None or self.model is None:
            self.show_snackbar("Please load an image first", "error")
            return
            
        try:
            # Show loading state
            self.result_container.content = ft.Column([
                ft.ProgressRing(width=50, height=50),
                ft.Text("Analyzing...", size=16),
            ], horizontal_alignment=ft.CrossAxisAlignment.CENTER, spacing=10)
            self.page.update()
            
            # Small delay for animation
            await asyncio.sleep(0.5)
            
            # Make prediction
            prediction = self.model.predict([self.processed_image])[0]
            probabilities = self.model.predict_proba([self.processed_image])[0]
            confidence = probabilities[prediction] * 100
            
            # Determine confidence color
            if confidence > 80:
                color = ft.Colors.GREEN
                conf_text = "High Confidence"
            elif confidence > 60:
                color = ft.Colors.YELLOW
                conf_text = "Medium Confidence"
            else:
                color = ft.Colors.RED
                conf_text = "Low Confidence"
                
            # Update result display
            self.result_container.content = ft.Column([
                ft.Text(f"Predicted Digit", size=16, weight=ft.FontWeight.W_500),
                ft.Text(
                    str(prediction),
                    size=80,
                    weight=ft.FontWeight.BOLD,
                    color=color
                ),
                ft.Row([
                    ft.Icon(ft.Icons.ANALYTICS, size=20, color=color),
                    ft.Text(f"{conf_text}: {confidence:.1f}%", size=14, color=color),
                ], alignment=ft.MainAxisAlignment.CENTER, spacing=5),
            ], horizontal_alignment=ft.CrossAxisAlignment.CENTER, spacing=0)
            
            # Update probability bars
            bars_container = self.page.controls[0].content.controls[5]
            bars_container.visible = True
            
            for i, (bar, label) in enumerate(self.probability_bars):
                prob = probabilities[i] * 100
                bar.width = prob * 2.5  # Scale to fit
                label.value = f"{prob:.1f}%"
                
                # Color based on probability
                if i == prediction:
                    bar.bgcolor = color
                else:
                    bar.bgcolor = "#3d3d56"
                    
            self.page.update()
            
        except Exception as e:
            self.show_snackbar(f"Prediction error: {str(e)}", "error")
            
    def clear_all(self, e):
        """Clear all data and reset UI"""
        self.current_image = None
        self.processed_image = None
        self.image_control.src_base64 = None
        self.processed_image_control.src_base64 = None
        self.predict_button.disabled = True
        
        # Reset result container
        self.result_container.content = ft.Column([
            ft.Text("Ready to predict", size=16, weight=ft.FontWeight.W_500),
            ft.Icon(ft.Icons.PSYCHOLOGY, size=60, color="#667eea"),
        ], horizontal_alignment=ft.CrossAxisAlignment.CENTER, spacing=10)
        
        # Hide probability bars
        bars_container = self.page.controls[0].content.controls[5]
        bars_container.visible = False
        
        self.page.update()
        self.show_snackbar("Cleared successfully", "info")
        
    def show_info_dialog(self, e):
        """Show information dialog"""
        dialog = ft.AlertDialog(
            modal=True,
            title=ft.Text("How It Works"),
            content=ft.Container(
                content=ft.Column([
                    ft.Text("📸 Step 1: Capture or Upload", weight=ft.FontWeight.BOLD),
                    ft.Text("Take a photo or upload an image of a handwritten digit (0-9).\n"),
                    
                    ft.Text("🔄 Step 2: Preprocessing", weight=ft.FontWeight.BOLD),
                    ft.Text("The image is converted to grayscale and resized to 8x8 pixels.\n"),
                    
                    ft.Text("🤖 Step 3: AI Prediction", weight=ft.FontWeight.BOLD),
                    ft.Text("A K-Nearest Neighbors model analyzes the processed image.\n"),
                    
                    ft.Text("📊 Step 4: Results", weight=ft.FontWeight.BOLD),
                    ft.Text("The predicted digit is displayed with confidence score and probability distribution."),
                ], scroll=ft.ScrollMode.AUTO),
                width=350,
                height=300,
            ),
            actions=[
                ft.TextButton("Close", on_click=lambda _: self.close_dialog(dialog)),
            ],
            actions_alignment=ft.MainAxisAlignment.END,
        )
        
        self.page.open(dialog)
        dialog.open = True
        self.page.update()
        
    def close_dialog(self, dialog):
        """Close dialog"""
        dialog.open = False
        self.page.update()
        
    def show_snackbar(self, message: str, type: str = "info"):
        """Show snackbar notification"""
        colors = {
            "success": ft.Colors.GREEN,
            "error": ft.Colors.RED,
            "info": ft.Colors.BLUE,
        }
        
        snackbar = ft.SnackBar(
            content=ft.Text(message),
            bgcolor=colors.get(type, ft.Colors.BLUE),
            duration=3000,
        )
        
        self.page.overlay.append(snackbar)
        snackbar.open = True
        self.page.update()
        
    def build(self) -> ft.Container:
        """Build the main UI"""
        return ft.Container(
            content=ft.Column([
                self.create_header(),
                self.create_input_section(),
                self.create_preview_section(),
                self.create_prediction_section(),
                self.create_action_buttons(),
                self.create_probability_bars(),
            ], spacing=0),
            width=400,
            height=780,
            bgcolor="#1a1a2e",
        )


def main(page: ft.Page):
    """Main entry point"""
    app = DigitRecognizerApp(page)
    page.add(app.build())


if __name__ == "__main__":
    ft.app(target=main)