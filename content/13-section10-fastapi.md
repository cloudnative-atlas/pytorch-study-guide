# The Complete PyTorch Learning Guide
## Section 10: Production Deployment with FastAPI

---

# SECTION 10: Production Deployment with FastAPI

This is the final section of the guide, and it is where everything comes full circle. In Section 1, you created your first tensor. In Section 6, you trained a CNN that recognizes images. In Section 8, you saved that model to disk. Now, in Section 10, you will take that saved model and turn it into a live web service: a REST API that accepts data over HTTP, runs it through your trained model, and returns predictions to the caller.

This is the bridge between "I built a model in a notebook" and "I deployed a model that people and applications can actually use." In production, your model does not live inside a Jupyter notebook. It lives inside a server process that listens for requests 24/7, processes them in milliseconds, and returns structured responses. The tool we will use for this is **FastAPI**, a modern, high-performance Python web framework that is perfectly suited for serving machine learning models.

By the end of this section, you will have a complete, production-quality inference server that loads a trained PyTorch model, accepts input data via HTTP POST requests, preprocesses the data, runs inference, and returns predictions with confidence scores. You will also learn how to containerize it with Docker for deployment to any cloud platform.

---

## 10.1 Jargon Buster -- Deployment and API Terminology

**REST API (Representational State Transfer Application Programming Interface)**: A web service that follows a set of conventions for how clients and servers communicate. Clients send HTTP requests to specific URLs (called endpoints), and the server responds with data (usually in JSON format). REST APIs are the standard way for applications to communicate over the internet. When your mobile app checks the weather, it is calling a REST API. When your model serves predictions, it will do so through a REST API.

**Endpoint (Route)**: A specific URL path that the server listens on, paired with an HTTP method. For example, `POST /predict` is an endpoint that accepts prediction requests. `GET /health` is an endpoint that reports whether the server is running. Each endpoint is defined as a Python function in FastAPI, decorated with the appropriate HTTP method.

**HTTP Methods**: The "verbs" of web communication. **GET** requests data from the server (like reading a web page). **POST** sends data to the server for processing (like submitting a form or requesting a prediction). For a model inference API, you will primarily use POST (to send input data and receive predictions) and GET (for health checks and metadata).

**Request Body**: The data sent by the client as part of a POST request. For a prediction endpoint, the request body contains the input features (pixel values, text, numerical features) that the model needs to make a prediction. In FastAPI, request bodies are defined as Pydantic models (Python classes that specify the expected fields and their types).

**Response Body**: The data the server sends back to the client. For a prediction endpoint, the response body contains the predicted class, the confidence score, and possibly additional metadata. In FastAPI, response bodies are also defined as Pydantic models.

**JSON (JavaScript Object Notation)**: The standard data format for REST APIs. JSON represents data as nested dictionaries and lists using a text-based format that is both human-readable and machine-parseable. A prediction request might look like `{"features": [1.2, 3.4, 5.6]}` and a response might look like `{"predicted_class": "cat", "confidence": 0.94}`. FastAPI automatically converts between Python objects and JSON.

**Pydantic**: A Python library for data validation that FastAPI uses extensively. You define a Pydantic model (a Python class with type-annotated fields), and Pydantic automatically validates that incoming data matches the expected types and constraints. If a client sends a string where an integer is expected, Pydantic returns a clear error message. This prevents your model from receiving malformed input that would cause a cryptic crash.

**FastAPI**: A modern Python web framework for building APIs. It is built on top of Starlette (for web handling) and Pydantic (for data validation). FastAPI is the preferred framework for ML model serving because it is fast (one of the fastest Python web frameworks, comparable to Node.js and Go), has automatic request validation (via Pydantic), generates interactive API documentation automatically (Swagger UI), supports asynchronous request handling (for high throughput), and has a clean, intuitive API that makes server code read almost like plain English.

**Uvicorn**: An ASGI (Asynchronous Server Gateway Interface) web server that runs FastAPI applications. When you start your inference server, you run it through Uvicorn, which handles accepting network connections, managing concurrent requests, and passing them to your FastAPI application. Think of Uvicorn as the receptionist who answers the phone and routes calls to the right department (your FastAPI endpoints).

**Inference**: Using a trained model to make predictions on new data, without any training or weight updates. Inference is what happens in production: the model's weights are frozen, and it simply transforms input data into output predictions. The inference pipeline consists of preprocessing the input (normalization, tensor conversion), running it through the model, and postprocessing the output (converting logits to class names and confidence scores).

**Latency**: The time between receiving a request and sending the response. For a prediction endpoint, latency includes data validation, preprocessing, model inference, and postprocessing. Typical latency targets are under 100 milliseconds for interactive applications (web apps, chatbots) and under 10 milliseconds for real-time systems (autonomous driving, high-frequency trading). A simple MLP serves predictions in 1-5ms; a large CNN takes 10-50ms; a transformer model takes 50-200ms (all on GPU).

**Throughput**: The number of requests the server can handle per second. Throughput depends on latency, concurrency (how many requests are processed simultaneously), and whether the server uses batching (grouping multiple requests into a single batch for more efficient GPU utilization).

**Docker**: A containerization platform that packages your application, its dependencies, and its runtime environment into a single, portable unit called a container. A Docker container runs the same way on any machine that has Docker installed, regardless of the host operating system. This eliminates "it works on my machine" problems and makes deployment to cloud platforms (AWS, GCP, Azure) straightforward.

**Health Check**: An endpoint (typically `GET /health`) that returns a simple response confirming that the server is running and the model is loaded. Load balancers, orchestration systems (Kubernetes), and monitoring tools poll this endpoint periodically to detect and replace unhealthy instances.

---

## 10.2 FastAPI Fundamentals -- Building Your First API

Before we build the model inference server, let us understand the basics of FastAPI by building a simple API that does not involve any machine learning. This isolates the web framework concepts from the model serving concepts, making both easier to understand.

### 10.2.1 The Simplest Possible FastAPI Application

```python
# ============================================================================
# File: hello_api.py
# The simplest FastAPI application — just two endpoints.
# Run with: uvicorn hello_api:app --reload
# ============================================================================

from fastapi import FastAPI

# Create the FastAPI application instance.
# This object IS your application. You attach endpoints to it,
# configure middleware on it, and Uvicorn serves it.
# The 'title' and 'version' appear in the auto-generated documentation.
app = FastAPI(
    title="My First API",
    version="1.0.0",
    description="A simple API to demonstrate FastAPI basics."
)

# ---- Endpoint 1: A GET endpoint ----
# The @app.get("/") decorator tells FastAPI:
# "When someone sends a GET request to the root URL (/), call this function."
# The function's return value is automatically converted to JSON.
@app.get("/")
def read_root():
    """
    The root endpoint. Returns a welcome message.

    This function is called a 'route handler' or 'endpoint function.'
    FastAPI calls it whenever a matching request arrives.
    """
    return {"message": "Welcome to my first API!"}
    # FastAPI automatically converts this Python dictionary to JSON:
    # {"message": "Welcome to my first API!"}

# ---- Endpoint 2: A GET endpoint with a path parameter ----
# The {name} in the URL is a path parameter.
# FastAPI extracts it from the URL and passes it as a function argument.
@app.get("/greet/{name}")
def greet(name: str):
    """Greet a user by name. The name comes from the URL path."""
    return {"greeting": f"Hello, {name}! Welcome to the API."}
    # Request: GET /greet/Pramodh
    # Response: {"greeting": "Hello, Pramodh! Welcome to the API."}

# To run this application:
# 1. Save this file as hello_api.py
# 2. Install dependencies: pip install fastapi uvicorn
# 3. Run: uvicorn hello_api:app --reload --host 0.0.0.0 --port 8000
#    - hello_api: the Python file name (without .py)
#    - app: the FastAPI instance variable name
#    - --reload: auto-restart when code changes (for development)
#    - --host 0.0.0.0: accept connections from any IP
#    - --port 8000: listen on port 8000
# 4. Open http://localhost:8000 in your browser to see the response
# 5. Open http://localhost:8000/docs to see the auto-generated API documentation
```

### 10.2.2 POST Endpoints with Request Bodies (Pydantic Models)

POST endpoints receive data from the client. In FastAPI, you define the expected data structure using a Pydantic model, and FastAPI automatically validates the incoming data against that structure.

```python
# ============================================================================
# File: calculator_api.py
# A POST endpoint with request validation via Pydantic.
# ============================================================================

from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Optional

app = FastAPI(title="Calculator API")

# A Pydantic model defines the SHAPE of the request data.
# When a client sends a POST request, FastAPI:
# 1. Parses the JSON body
# 2. Validates every field against its type annotation
# 3. Returns a clear error if validation fails
# 4. Passes the validated data to your function as a Python object
class CalculationRequest(BaseModel):
    """
    Defines what the client must send in the request body.

    Each field has a type annotation (float, str) and an optional
    description via Field(). If the client sends data that does not
    match these types, FastAPI returns a 422 Validation Error with
    a detailed message explaining what was wrong.
    """
    a: float = Field(..., description="The first number")
    b: float = Field(..., description="The second number")
    operation: str = Field(
        default="add",
        description="The operation to perform: add, subtract, multiply, divide"
    )
    # The '...' in Field(...) means the field is required (no default).
    # Fields with a default value are optional.

class CalculationResponse(BaseModel):
    """Defines what the server sends back."""
    result: float
    operation: str
    message: str

@app.post("/calculate", response_model=CalculationResponse)
def calculate(request: CalculationRequest):
    """
    Perform a calculation.

    FastAPI sees that 'request' has type CalculationRequest (a Pydantic model),
    so it knows to parse the request body as JSON and validate it against
    CalculationRequest's field definitions.

    The response_model=CalculationResponse tells FastAPI to validate the
    response and include the response schema in the auto-generated docs.
    """
    if request.operation == "add":
        result = request.a + request.b
    elif request.operation == "subtract":
        result = request.a - request.b
    elif request.operation == "multiply":
        result = request.a * request.b
    elif request.operation == "divide":
        if request.b == 0:
            return CalculationResponse(
                result=0.0,
                operation=request.operation,
                message="Error: division by zero"
            )
        result = request.a / request.b
    else:
        return CalculationResponse(
            result=0.0,
            operation=request.operation,
            message=f"Unknown operation: {request.operation}"
        )

    return CalculationResponse(
        result=result,
        operation=request.operation,
        message=f"{request.a} {request.operation} {request.b} = {result}"
    )

# Client sends (as JSON):
# {"a": 10.5, "b": 3.2, "operation": "multiply"}
#
# Server responds (as JSON):
# {"result": 33.6, "operation": "multiply", "message": "10.5 multiply 3.2 = 33.6"}
#
# If the client sends invalid data like {"a": "hello", "b": 3}:
# FastAPI automatically returns a 422 error:
# {"detail": [{"msg": "value is not a valid float", "type": "type_error.float"}]}
```

The Pydantic validation is one of FastAPI's most valuable features for model serving. It ensures that your model never receives malformed input that would cause a cryptic PyTorch error (like trying to create a tensor from a string). Instead, the client gets a clear, descriptive error message explaining exactly what was wrong with their request.

---

## 10.3 Building the Model Inference Server -- Step by Step

Now let us build the real thing: a FastAPI server that loads a trained PyTorch model and serves predictions. We will build it incrementally, explaining every design decision.

### 10.3.1 Project Structure

A well-organized project separates concerns into distinct files. Here is the structure we will build.

```
inference_server/
    app.py              # The FastAPI application (endpoints, startup logic)
    model.py            # Model loading and inference logic
    schemas.py          # Pydantic models for request/response validation
    config.py           # Configuration (paths, device, class names)
    requirements.txt    # Python dependencies
    Dockerfile          # Container definition for deployment
    model_weights.pth   # The saved model weights (from Section 8)
```

### 10.3.2 Step 1: Configuration (config.py)

Centralizing configuration makes it easy to change settings without modifying the application code. Environment variables allow different configurations for development and production without changing any files.

```python
# ============================================================================
# File: config.py
# Centralized configuration for the inference server.
# ============================================================================

import torch
import os

# --- Device selection ---
# In production, you typically know whether the server has a GPU.
# Using an environment variable lets you configure this without changing code.
# Default: use GPU if available, otherwise CPU.
DEVICE = torch.device(os.getenv("DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))

# --- Model configuration ---
# These must match the architecture used during training (Section 6).
MODEL_WEIGHTS_PATH = os.getenv("MODEL_PATH", "model_weights.pth")
NUM_CLASSES = 10
INPUT_SIZE = 20  # Number of input features (for tabular data)
                  # For image models, this would be the image dimensions.

# --- Class names ---
# Maps the integer class index (model output) to a human-readable name.
# Must be in the same order as used during training.
CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# --- Preprocessing parameters ---
# These MUST match the normalization used during training (Section 5.4).
# If you normalized training data with mean=[0.5] and std=[0.5],
# you MUST apply the exact same normalization here.
# Using different normalization is one of the most common deployment bugs.
FEATURE_MEAN = [0.0] * INPUT_SIZE  # Replace with actual training set means
FEATURE_STD = [1.0] * INPUT_SIZE   # Replace with actual training set stds

# --- Server configuration ---
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))
```

### 10.3.3 Step 2: Model Loading and Inference Logic (model.py)

This module handles loading the model from disk and running inference. Separating this from the API code keeps the server clean and makes the model logic testable independently.

```python
# ============================================================================
# File: model.py
# Model loading and inference logic.
# This module is the bridge between the saved model (Section 8)
# and the API endpoints (app.py).
# ============================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, List
import config

class ImageClassifier(nn.Module):
    """
    The exact same model architecture used during training (Section 6).

    CRITICAL: The architecture here must EXACTLY match what was used during
    training. If training used 3 conv layers with 32, 64, 128 filters,
    this class must define the same 3 conv layers with the same sizes.
    Even a single mismatch will cause load_state_dict() to fail with a
    size mismatch error (Section 8.7.2).

    In a production setting, you would either:
    1. Import the model class from the training codebase, or
    2. Duplicate the class definition here (simpler for deployment), or
    3. Use a model registry that maps model names to architectures.
    """

    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class ModelService:
    """
    Encapsulates all model-related operations: loading, preprocessing,
    inference, and postprocessing.

    This class follows the 'Service' pattern: it is instantiated once
    at server startup and shared across all request handlers. This ensures
    the model is loaded into memory (and GPU) only once, not on every request.
    """

    def __init__(self):
        self.model = None
        self.device = config.DEVICE
        self.class_names = config.CLASS_NAMES
        self.is_loaded = False

    def load_model(self):
        """
        Load the trained model from disk into memory.

        This method is called ONCE during server startup (in app.py's
        lifespan event). It should NOT be called on every request,
        because loading a model from disk takes hundreds of milliseconds
        to seconds, which would make every prediction unacceptably slow.

        The three steps are:
        1. Create a fresh model instance (same architecture as training).
        2. Load the saved weights from disk into the model.
        3. Set the model to evaluation mode and move it to the target device.
        """
        print(f"Loading model from '{config.MODEL_WEIGHTS_PATH}'...")
        print(f"Target device: {self.device}")

        # Step 1: Create the model architecture.
        self.model = ImageClassifier(num_classes=config.NUM_CLASSES)

        # Step 2: Load the trained weights (Section 8.2.3).
        # map_location ensures the weights are loaded to the correct device,
        # even if the model was saved on a different device.
        state_dict = torch.load(
            config.MODEL_WEIGHTS_PATH,
            map_location=self.device
        )
        self.model.load_state_dict(state_dict)

        # Step 3: Set to evaluation mode (Section 2.6.4).
        # This is CRITICAL. Without model.eval():
        # - Dropout randomly zeros neurons, giving different predictions each time.
        # - BatchNorm uses batch statistics instead of the stable running statistics
        #   learned during training, degrading prediction quality.
        self.model.eval()

        # Step 4: Move to the target device.
        self.model = self.model.to(self.device)

        self.is_loaded = True
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"Model loaded successfully: {total_params:,} parameters on {self.device}")

    def preprocess(self, features: List[float]) -> torch.Tensor:
        """
        Convert raw input data into the tensor format the model expects.

        This preprocessing must EXACTLY match what was done during training
        (Section 5.4). If the training pipeline normalized features using
        z-score normalization with specific mean and std values, this
        method must apply the same normalization with the same values.

        Using different preprocessing between training and inference is
        one of the most common and hardest-to-debug deployment bugs.
        The model will not crash, but it will produce garbage predictions
        because it is seeing data in a different distribution than what
        it was trained on.

        Args:
            features: A list of numerical values (the raw input).

        Returns:
            A tensor of shape [1, num_features] ready for the model.
            The leading 1 is the batch dimension (a batch of 1 sample).
        """
        # Convert the Python list to a PyTorch tensor.
        tensor = torch.tensor(features, dtype=torch.float32)

        # Apply the same normalization used during training.
        mean = torch.tensor(config.FEATURE_MEAN, dtype=torch.float32)
        std = torch.tensor(config.FEATURE_STD, dtype=torch.float32)
        normalized = (tensor - mean) / std

        # Add the batch dimension: [num_features] -> [1, num_features].
        # The model expects a batch (even for a single sample).
        # (Section 1.5.4 explained unsqueeze for adding dimensions.)
        batched = normalized.unsqueeze(0)

        # Move to the same device as the model.
        batched = batched.to(self.device)

        return batched

    def predict(self, features: List[float]) -> dict:
        """
        Run the full inference pipeline: preprocess -> model -> postprocess.

        This is the main method that the API endpoint calls. It takes
        raw input data and returns a structured prediction result.

        Args:
            features: A list of numerical values (the raw input).

        Returns:
            A dictionary with:
            - predicted_class (str): The human-readable class name.
            - class_index (int): The integer class index.
            - confidence (float): The model's confidence (0 to 1).
            - probabilities (dict): Probability for each class.
        """
        # Preprocess the raw input into a model-ready tensor.
        input_tensor = self.preprocess(features)

        # Run inference with gradient tracking disabled.
        # torch.no_grad() saves memory and computation because we do not
        # need gradients during inference (Section 2.6.1).
        with torch.no_grad():
            # Forward pass: input -> model -> logits.
            logits = self.model(input_tensor)        # Shape: [1, num_classes]

            # Convert logits to probabilities using softmax (Section 1.5.1).
            # Softmax converts raw scores into positive numbers that sum to 1,
            # interpretable as the model's confidence for each class.
            probabilities = F.softmax(logits, dim=1)  # Shape: [1, num_classes]

        # Extract the prediction: the class with the highest probability.
        confidence, class_index = probabilities.max(dim=1)

        # Convert tensors to Python types for JSON serialization.
        # .item() extracts a scalar tensor's value as a Python number.
        # .cpu() moves the tensor to CPU (required before .tolist()).
        class_idx = class_index.item()
        conf = confidence.item()
        all_probs = probabilities[0].cpu().tolist()

        # Build the probability breakdown (class name -> probability).
        prob_breakdown = {
            name: round(prob, 4)
            for name, prob in zip(self.class_names, all_probs)
        }

        return {
            "predicted_class": self.class_names[class_idx],
            "class_index": class_idx,
            "confidence": round(conf, 4),
            "probabilities": prob_breakdown,
        }


# Create a singleton instance that will be shared across all requests.
# This is created at import time but the model is not loaded yet.
# The model loading happens in app.py's startup event.
model_service = ModelService()
```

### 10.3.4 Step 3: Request and Response Schemas (schemas.py)

Pydantic models define the contract between the client and the server: what data the client must send and what data the server will return. This contract is enforced automatically by FastAPI, ensuring both sides speak the same language.

```python
# ============================================================================
# File: schemas.py
# Pydantic models for request and response validation.
# These define the API contract — the shape of data going in and coming out.
# ============================================================================

from pydantic import BaseModel, Field
from typing import List, Dict, Optional

class PredictionRequest(BaseModel):
    """
    The data that the client sends to request a prediction.

    Pydantic validates every field automatically. If a client sends
    a string where a list of floats is expected, FastAPI returns a
    422 Validation Error with a clear message — your model code
    never sees the invalid data.

    The Field() function adds metadata: descriptions (shown in the
    auto-generated docs), examples (used in the docs' "Try it out"
    feature), and constraints (min/max values, minimum list length).
    """
    features: List[float] = Field(
        ...,                           # ... means required (no default)
        description="Input features as a list of numbers.",
        min_length=1,                  # Must have at least 1 feature
        example=[0.5, -0.3, 1.2, 0.8, -0.1, 0.6, 0.3, -0.7, 0.9, 0.1,
                 -0.4, 0.2, 0.8, -0.5, 0.3, 0.7, -0.2, 0.4, 0.6, -0.1]
    )

class PredictionResponse(BaseModel):
    """
    The data that the server sends back after making a prediction.

    This structure is the API's "output contract." Clients can rely
    on this structure being consistent across all responses.
    """
    predicted_class: str = Field(
        ...,
        description="The human-readable name of the predicted class."
    )
    class_index: int = Field(
        ...,
        description="The integer index of the predicted class (0-indexed)."
    )
    confidence: float = Field(
        ...,
        description="The model's confidence in its prediction (0.0 to 1.0)."
    )
    probabilities: Dict[str, float] = Field(
        ...,
        description="Probability for each class (class name -> probability)."
    )

class HealthResponse(BaseModel):
    """Response from the health check endpoint."""
    status: str
    model_loaded: bool
    device: str
    message: str

class ErrorResponse(BaseModel):
    """Response when an error occurs."""
    error: str
    detail: str
```

### 10.3.5 Step 4: The FastAPI Application (app.py)

This is the main file that ties everything together. It creates the FastAPI application, loads the model at startup, and defines the endpoints that clients interact with.

```python
# ============================================================================
# File: app.py
# The main FastAPI application — the heart of the inference server.
#
# Run with: uvicorn app:app --host 0.0.0.0 --port 8000
# Docs at:  http://localhost:8000/docs
# ============================================================================

import time
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import config
from model import model_service
from schemas import (
    PredictionRequest,
    PredictionResponse,
    HealthResponse,
    ErrorResponse,
)

# ================================================================
# APPLICATION LIFESPAN: Startup and Shutdown Events
# ================================================================
# The lifespan context manager runs code at two points:
# 1. BEFORE the server starts accepting requests (startup)
# 2. AFTER the server stops accepting requests (shutdown)
#
# We use startup to load the model into memory (and GPU).
# Loading the model here means it happens ONCE, not on every request.
# A typical model load takes 0.5 to 5 seconds, which is acceptable
# at startup but would be catastrophic on every request.

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manage the application's lifespan.

    Everything before 'yield' runs at startup.
    Everything after 'yield' runs at shutdown.
    """
    # --- STARTUP ---
    print("=" * 50)
    print("Starting inference server...")
    start_time = time.time()

    try:
        model_service.load_model()
        elapsed = time.time() - start_time
        print(f"Server ready in {elapsed:.2f}s")
    except FileNotFoundError:
        print(f"ERROR: Model file not found at '{config.MODEL_WEIGHTS_PATH}'")
        print("The server will start but predictions will fail.")
        print("Save a model using the code from Section 8 and update the path.")
    except Exception as e:
        print(f"ERROR loading model: {e}")

    print("=" * 50)

    yield  # Server is running, handling requests

    # --- SHUTDOWN ---
    print("Shutting down inference server...")

# ================================================================
# CREATE THE FASTAPI APPLICATION
# ================================================================
app = FastAPI(
    title="PyTorch Model Inference API",
    description=(
        "A production-quality REST API for serving PyTorch model predictions. "
        "Built as part of the Complete PyTorch Learning Guide (Section 10)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# ================================================================
# CORS MIDDLEWARE
# ================================================================
# CORS (Cross-Origin Resource Sharing) controls which websites can
# call your API. Without this, a web page at example.com cannot make
# requests to your API at api.example.com — the browser blocks it.
# For development, we allow all origins. In production, restrict this
# to only the domains that should have access.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],        # Allow all domains (restrict in production)
    allow_credentials=True,
    allow_methods=["*"],        # Allow all HTTP methods
    allow_headers=["*"],        # Allow all headers
)

# ================================================================
# ENDPOINT: Health Check
# ================================================================
@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["System"],
    summary="Check server health"
)
def health_check():
    """
    Returns the server's health status and model loading state.

    This endpoint is called by:
    - Load balancers (to decide whether to send traffic to this instance)
    - Kubernetes (to decide whether to restart the pod)
    - Monitoring systems (to alert if the server is down)
    - Developers (to quickly verify the server is running)

    It should be lightweight (no model inference) and always respond quickly.
    """
    return HealthResponse(
        status="healthy" if model_service.is_loaded else "degraded",
        model_loaded=model_service.is_loaded,
        device=str(config.DEVICE),
        message="Model loaded and ready for predictions."
                if model_service.is_loaded
                else "Model not loaded. Predictions will fail."
    )

# ================================================================
# ENDPOINT: Model Information
# ================================================================
@app.get(
    "/model/info",
    tags=["Model"],
    summary="Get model metadata"
)
def model_info():
    """
    Returns metadata about the loaded model.

    Useful for debugging and for clients that need to know
    what classes the model supports or how many features it expects.
    """
    info = {
        "model_loaded": model_service.is_loaded,
        "num_classes": config.NUM_CLASSES,
        "class_names": config.CLASS_NAMES,
        "input_size": config.INPUT_SIZE,
        "device": str(config.DEVICE),
    }
    if model_service.is_loaded and model_service.model is not None:
        info["total_parameters"] = sum(
            p.numel() for p in model_service.model.parameters()
        )
    return info

# ================================================================
# ENDPOINT: Prediction
# ================================================================
@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["Prediction"],
    summary="Get a model prediction",
    responses={
        400: {"model": ErrorResponse, "description": "Invalid input"},
        503: {"model": ErrorResponse, "description": "Model not loaded"},
    }
)
def predict(request: PredictionRequest):
    """
    Accept input features and return a model prediction.

    This is the main endpoint of the inference server. The workflow is:
    1. Validate the request (Pydantic does this automatically).
    2. Check that the model is loaded.
    3. Validate the input dimensions.
    4. Run the inference pipeline (preprocess -> model -> postprocess).
    5. Return the structured prediction.

    The request body must be a JSON object with a 'features' field
    containing a list of numerical values matching the model's expected
    input size.
    """
    # Check that the model is loaded and ready.
    if not model_service.is_loaded:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded. The server may still be starting up."
        )

    # Validate input dimensions.
    # The model expects a specific number of features. If the client
    # sends the wrong number, we return a clear error instead of letting
    # PyTorch crash with a cryptic shape mismatch.
    expected = config.INPUT_SIZE
    received = len(request.features)
    if received != expected:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Expected {expected} features but received {received}. "
                f"Please send exactly {expected} numerical values."
            )
        )

    # Run inference.
    try:
        start_time = time.time()
        result = model_service.predict(request.features)
        inference_time = time.time() - start_time

        # Add inference timing to the response (useful for monitoring).
        result["inference_time_ms"] = round(inference_time * 1000, 2)

        return PredictionResponse(**result)

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Inference failed: {str(e)}"
        )

# ================================================================
# ENDPOINT: Batch Prediction
# ================================================================
@app.post(
    "/predict/batch",
    tags=["Prediction"],
    summary="Get predictions for multiple samples"
)
def predict_batch(requests: List[PredictionRequest]):
    """
    Accept multiple samples and return predictions for all of them.

    Batch prediction is more efficient than sending individual requests
    because it amortizes the overhead of data transfer and GPU kernel
    launches across multiple samples.
    """
    if not model_service.is_loaded:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    results = []
    for req in requests:
        if len(req.features) != config.INPUT_SIZE:
            results.append({
                "error": f"Expected {config.INPUT_SIZE} features, got {len(req.features)}"
            })
        else:
            results.append(model_service.predict(req.features))

    return {"predictions": results, "count": len(results)}

# We need to import List for the batch endpoint
from typing import List

# ================================================================
# RUNNING THE SERVER
# ================================================================
# When this file is run directly (python app.py), start Uvicorn.
# In production, you would run: uvicorn app:app --host 0.0.0.0 --port 8000
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app:app",
        host=config.HOST,
        port=config.PORT,
        reload=True     # Auto-reload on code changes (disable in production)
    )
```

---

## 10.4 Testing the API

### 10.4.1 Using the Auto-Generated Documentation

FastAPI automatically generates interactive API documentation at `http://localhost:8000/docs` (Swagger UI) and `http://localhost:8000/redoc` (ReDoc). You can test every endpoint directly from the browser without writing any client code. Click the "Try it out" button on any endpoint, fill in the example data, and click "Execute" to see the response.

### 10.4.2 Testing with Python (requests library)

```python
# ============================================================================
# File: test_api.py
# Test the inference API using Python's requests library.
# Run this AFTER starting the server with uvicorn.
# ============================================================================

import requests
import json
import time

BASE_URL = "http://localhost:8000"

def test_health():
    """Test the health check endpoint."""
    print("=" * 50)
    print("TEST: Health Check")
    response = requests.get(f"{BASE_URL}/health")
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    assert response.status_code == 200
    print("PASSED\n")

def test_model_info():
    """Test the model info endpoint."""
    print("=" * 50)
    print("TEST: Model Info")
    response = requests.get(f"{BASE_URL}/model/info")
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    assert response.status_code == 200
    print("PASSED\n")

def test_prediction():
    """Test the prediction endpoint with valid data."""
    print("=" * 50)
    print("TEST: Single Prediction")
    payload = {
        "features": [0.5, -0.3, 1.2, 0.8, -0.1, 0.6, 0.3, -0.7, 0.9, 0.1,
                      -0.4, 0.2, 0.8, -0.5, 0.3, 0.7, -0.2, 0.4, 0.6, -0.1]
    }
    response = requests.post(f"{BASE_URL}/predict", json=payload)
    print(f"Status Code: {response.status_code}")
    result = response.json()
    print(f"Predicted Class: {result['predicted_class']}")
    print(f"Confidence:      {result['confidence']:.1%}")
    print(f"Probabilities:   {json.dumps(result['probabilities'], indent=2)}")
    assert response.status_code == 200
    print("PASSED\n")

def test_invalid_input():
    """Test that invalid input returns a proper error."""
    print("=" * 50)
    print("TEST: Invalid Input (wrong number of features)")
    payload = {"features": [1.0, 2.0, 3.0]}   # Too few features
    response = requests.post(f"{BASE_URL}/predict", json=payload)
    print(f"Status Code: {response.status_code}")
    print(f"Response: {response.json()}")
    assert response.status_code == 400
    print("PASSED\n")

def test_latency():
    """Measure prediction latency over multiple requests."""
    print("=" * 50)
    print("TEST: Latency Measurement")
    payload = {
        "features": [0.5] * 20
    }
    latencies = []
    for i in range(20):
        start = time.time()
        response = requests.post(f"{BASE_URL}/predict", json=payload)
        elapsed = (time.time() - start) * 1000
        latencies.append(elapsed)

    avg = sum(latencies) / len(latencies)
    p50 = sorted(latencies)[len(latencies) // 2]
    p95 = sorted(latencies)[int(len(latencies) * 0.95)]
    print(f"  Average: {avg:.1f}ms")
    print(f"  P50:     {p50:.1f}ms")
    print(f"  P95:     {p95:.1f}ms")
    print("PASSED\n")

if __name__ == "__main__":
    test_health()
    test_model_info()
    test_prediction()
    test_invalid_input()
    test_latency()
    print("All tests passed!")
```

### 10.4.3 Testing with curl (Command Line)

```bash
# Health check
curl http://localhost:8000/health

# Model info
curl http://localhost:8000/model/info

# Make a prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [0.5, -0.3, 1.2, 0.8, -0.1, 0.6, 0.3, -0.7, 0.9, 0.1, -0.4, 0.2, 0.8, -0.5, 0.3, 0.7, -0.2, 0.4, 0.6, -0.1]}'
```

---

## 10.5 Containerization with Docker

Docker packages your application, its dependencies, the model weights, and the runtime environment into a single portable container. This container runs identically on your laptop, a cloud VM, or a Kubernetes cluster. Docker eliminates the "but it works on my machine" problem and makes deployment reproducible.

### 10.5.1 The Requirements File

```
# ============================================================================
# File: requirements.txt
# Python dependencies for the inference server.
# ============================================================================
torch>=2.0.0
fastapi>=0.100.0
uvicorn>=0.23.0
pydantic>=2.0.0
```

### 10.5.2 The Dockerfile

```dockerfile
# ============================================================================
# File: Dockerfile
# Container definition for the inference server.
#
# Build: docker build -t pytorch-inference .
# Run:   docker run -p 8000:8000 pytorch-inference
# ============================================================================

# --- Base Image ---
# Use the official Python slim image to keep the container small.
# For GPU support, use nvidia/cuda:12.1.0-runtime-ubuntu22.04 instead.
FROM python:3.11-slim

# --- Set working directory ---
# All subsequent commands run relative to this directory.
WORKDIR /app

# --- Install dependencies first (for Docker layer caching) ---
# By copying requirements.txt BEFORE the application code, Docker
# can cache the dependency installation layer. This means that if
# you change your code but not your dependencies, rebuilding the
# image is fast (only the code layer is rebuilt).
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# --- Copy application code and model weights ---
COPY config.py .
COPY model.py .
COPY schemas.py .
COPY app.py .
COPY model_weights.pth .

# --- Expose the port ---
# This tells Docker that the container listens on port 8000.
# It does not actually publish the port — that happens at 'docker run -p'.
EXPOSE 8000

# --- Health check ---
# Docker (and orchestrators like Kubernetes) use this to verify
# the container is healthy.
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1

# --- Start command ---
# When the container starts, run Uvicorn to serve the FastAPI application.
# --workers 1: single worker process (increase for CPU-bound workloads).
# For GPU inference, keep workers=1 because GPU memory is shared.
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
```

### 10.5.3 Building and Running the Container

```bash
# Build the Docker image (run this in the inference_server/ directory)
docker build -t pytorch-inference .

# Run the container
docker run -p 8000:8000 pytorch-inference
# -p 8000:8000 maps port 8000 inside the container to port 8000 on the host.
# Now http://localhost:8000/docs shows your API documentation.

# For GPU support (requires nvidia-container-toolkit):
docker run --gpus all -p 8000:8000 pytorch-inference

# Run in the background (detached mode):
docker run -d -p 8000:8000 --name my-model-server pytorch-inference

# Check logs:
docker logs my-model-server

# Stop the container:
docker stop my-model-server
```

---

## 10.6 Production Best Practices

### 10.6.1 Model Versioning

In production, you will deploy multiple versions of a model over time. It is essential to track which version is currently serving, so you can roll back if a new version performs worse.

```python
# Add to config.py:
MODEL_VERSION = "v1.2.0"

# Add to the /model/info endpoint:
# "model_version": config.MODEL_VERSION
```

### 10.6.2 Request Logging

Logging every prediction request (with input summary, output, and timing) provides valuable data for monitoring model performance in production and debugging issues.

```python
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("inference")

# Inside the predict endpoint:
# logger.info(
#     f"Prediction: class={result['predicted_class']}, "
#     f"confidence={result['confidence']:.3f}, "
#     f"time={inference_time*1000:.1f}ms"
# )
```

### 10.6.3 Input Validation Beyond Pydantic

Pydantic validates types and basic constraints. For model-specific validation (like checking that feature values are in a reasonable range), add custom checks.

```python
# Inside the predict endpoint, after Pydantic validation:
features = request.features

# Check for NaN or infinite values (which would produce garbage predictions)
import math
if any(math.isnan(f) or math.isinf(f) for f in features):
    raise HTTPException(
        status_code=400,
        detail="Input contains NaN or infinite values."
    )

# Check for extreme values (potential data quality issue)
if any(abs(f) > 1000 for f in features):
    logger.warning(f"Extreme feature values detected: max={max(abs(f) for f in features)}")
```

### 10.6.4 Graceful Error Handling

The server should never return a raw Python traceback to the client. Every error should be caught and returned as a structured JSON response with a clear message.

```python
from fastapi import Request
from fastapi.responses import JSONResponse

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Catch any unhandled exception and return a clean JSON error."""
    logger.error(f"Unhandled error: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "detail": "An unexpected error occurred. Please try again later."
        }
    )
```

---

## 10.7 Hands-On Code -- Complete Runnable Server

This single cell creates all the files needed for the inference server and provides a mock model for testing. You can run this in Colab to see the API in action, or save the files locally to run a real server.

```python
# ============================================================================
# COMPLETE INFERENCE SERVER DEMO
# This creates a model, saves it, builds the server, and runs a test.
# ============================================================================
import torch
import torch.nn as nn
import torch.nn.functional as F
import json
import os

# === Step 1: Create and save a mock model ===
class SimpleModel(nn.Module):
    def __init__(self, input_size=20, num_classes=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, num_classes),
        )
    def forward(self, x):
        return self.net(x)

model = SimpleModel()
torch.save(model.state_dict(), "model_weights.pth")

# Save metadata
metadata = {
    "input_size": 20,
    "num_classes": 5,
    "class_names": ["airplane", "automobile", "bird", "cat", "deer"],
}
with open("model_metadata.json", "w") as f:
    json.dump(metadata, f)

print("Model and metadata saved.\n")

# === Step 2: Demonstrate the inference pipeline ===
# This is what the server does on each request.
model.eval()
device = torch.device("cpu")

# Simulate a request
raw_features = [0.5, -0.3, 1.2, 0.8, -0.1, 0.6, 0.3, -0.7, 0.9, 0.1,
                -0.4, 0.2, 0.8, -0.5, 0.3, 0.7, -0.2, 0.4, 0.6, -0.1]

# Preprocess
input_tensor = torch.tensor(raw_features, dtype=torch.float32).unsqueeze(0)

# Inference
with torch.no_grad():
    logits = model(input_tensor)
    probs = F.softmax(logits, dim=1)
    confidence, predicted = probs.max(dim=1)

# Postprocess
class_names = metadata["class_names"]
result = {
    "predicted_class": class_names[predicted.item()],
    "confidence": f"{confidence.item():.1%}",
    "probabilities": {
        name: f"{prob:.4f}" for name, prob in zip(class_names, probs[0].tolist())
    },
}

print("Inference Result:")
print(json.dumps(result, indent=2))
print(f"\nThis is exactly what the /predict endpoint returns.")
print(f"\nTo run the full server:")
print(f"  1. pip install fastapi uvicorn")
print(f"  2. Save the app.py, model.py, schemas.py, config.py files")
print(f"  3. Run: uvicorn app:app --reload")
print(f"  4. Open: http://localhost:8000/docs")
```

---

## 10.8 Section 10 Summary -- What You Learned and Why It Matters

This section completed the journey from a trained model to a production-ready inference service. Let us trace how every piece of the guide contributed to this final result.

**FastAPI** provides the web framework that turns your Python inference code into a REST API accessible over HTTP. It handles request parsing, input validation (via Pydantic), response serialization, error handling, and auto-generated documentation. The framework's speed and simplicity make it the natural choice for ML model serving.

**Pydantic models** (schemas.py) define the contract between client and server. `PredictionRequest` specifies that the client must send a list of floats. `PredictionResponse` specifies that the server returns a class name, confidence, and probability breakdown. Pydantic validates every request automatically, ensuring your model never receives malformed input.

**The model service** (model.py) encapsulates the entire inference pipeline. It loads the model once at startup (using the state dict pattern from Section 8), preprocesses raw input using the same normalization as training (from Section 5), runs inference with `torch.no_grad()` (from Section 2), converts logits to probabilities with softmax (from Section 1), and returns structured results. Every step in this pipeline traces back to a specific section of the guide.

**The lifespan event** in app.py ensures the model is loaded into memory (and GPU) once at startup, not on every request. This is critical for performance: loading a model from disk takes hundreds of milliseconds, while running inference on an already-loaded model takes single-digit milliseconds.

**Error handling** at multiple levels (Pydantic validation, dimension checking, try/except around inference, global exception handler) ensures the server never returns raw Python tracebacks and always gives clients clear, actionable error messages.

**Docker containerization** packages the application, dependencies, and model weights into a portable unit that runs identically on any machine. The Dockerfile uses layer caching (copying requirements.txt before code) for fast rebuilds, includes a health check for orchestration systems, and configures Uvicorn for production use.

**The complete journey**: You started with Python fundamentals and mathematical intuition. You built tensors (Section 1), learned how gradients flow (Section 2), designed neural networks (Section 3), ran training loops (Section 4), built data pipelines (Section 5), trained a CNN on real images (Section 6), evaluated its performance thoroughly (Section 7), saved it to disk (Section 8), enhanced it with transfer learning (Section 9), and now deployed it as a live API (Section 10). Every section built on the ones before it, and every concept appeared in the final product.

You now have the complete skill set to take a machine learning problem from raw data to a production service. The foundation you have built -- understanding what happens at every layer of abstraction, from individual tensor operations to HTTP request handling -- will serve you well as you encounter more complex architectures, larger datasets, and more demanding deployment environments.

---

*End of Section 10. End of the Complete PyTorch Learning Guide.*

*You have journeyed from `torch.tensor([1, 2, 3])` to a live REST API serving predictions. Every line of code along the way was explained, every concept was motivated, and every jargon term was defined. The fundamentals you have learned here apply to every deep learning project you will ever work on, regardless of the specific architecture, dataset, or deployment target. Go build something remarkable.*
