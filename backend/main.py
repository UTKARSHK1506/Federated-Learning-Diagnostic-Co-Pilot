import os
import sys

# Ensure project root is in sys.path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from fastapi import FastAPI, HTTPException, Header, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from typing import Optional, List

from backend.schemas import (
    PatientPredictRequest, PredictionResponse, ModelInfoResponse, HealthResponse,
    UserRegisterRequest, UserLoginRequest, UserResponse, AuthResponse,
    AssessmentSaveRequest, AssessmentItemResponse
)
from backend.model_service import model_service
from backend.auth_service import AuthService

app = FastAPI(
    title="CardioSense API",
    description="REST API service for cardiovascular risk prediction, clinical user authentication, and assessment records.",
    version="1.1.0"
)

# Enable CORS for web and client access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_current_user(authorization: Optional[str] = Header(None)) -> dict:
    """
    Dependency resolving the authenticated user from the Bearer token header.
    """
    if not authorization:
        raise HTTPException(status_code=401, detail="Authentication required")
    
    parts = authorization.split()
    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise HTTPException(status_code=401, detail="Invalid authorization header format")
    
    token = parts[1]
    user = AuthService.get_user_by_token(token)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid or expired session token")
    return user


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check():
    """
    Health check endpoint returning system status.
    """
    return HealthResponse(status="ok")


@app.get("/model-info", response_model=ModelInfoResponse, tags=["Model Info"])
def get_model_info():
    """
    Returns information about the deployed federated global model.
    """
    return model_service.get_info()


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
def predict_cardio_risk(patient: PatientPredictRequest):
    """
    Predicts cardiovascular disease risk for a single patient record.
    """
    return model_service.predict(patient)


# ============================================================================
# Authentication Endpoints
# ============================================================================

@app.post("/auth/register", response_model=AuthResponse, tags=["Authentication"])
def register(req: UserRegisterRequest):
    """
    Registers a new clinical account and returns an authenticated session token.
    """
    try:
        user, token = AuthService.register_user(req.name, req.email, req.password)
        return AuthResponse(user=UserResponse(**user), token=token)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/auth/login", response_model=AuthResponse, tags=["Authentication"])
def login(req: UserLoginRequest):
    """
    Authenticates with email and password and returns a session token.
    """
    try:
        user, token = AuthService.login_user(req.email, req.password)
        return AuthResponse(user=UserResponse(**user), token=token)
    except ValueError as e:
        raise HTTPException(status_code=401, detail=str(e))


@app.get("/auth/me", response_model=UserResponse, tags=["Authentication"])
def get_me(user: dict = Depends(get_current_user)):
    """
    Returns the currently authenticated user's profile.
    """
    return UserResponse(**user)


@app.post("/auth/logout", tags=["Authentication"])
def logout(authorization: Optional[str] = Header(None)):
    """
    Terminates the active session token.
    """
    if authorization:
        parts = authorization.split()
        if len(parts) == 2 and parts[0].lower() == "bearer":
            AuthService.logout(parts[1])
    return {"status": "logged_out"}


# ============================================================================
# Authenticated User Assessment History & Dashboard Endpoints
# ============================================================================

@app.post("/user/assessments", tags=["Assessments"])
def save_assessment(req: AssessmentSaveRequest, user: dict = Depends(get_current_user)):
    """
    Saves an assessment to the authenticated user's persistent record in SQLite.
    """
    saved = AuthService.save_assessment(user["id"], req.dict())
    return saved


@app.get("/user/assessments", response_model=List[AssessmentItemResponse], tags=["Assessments"])
def list_assessments(user: dict = Depends(get_current_user)):
    """
    Retrieves all assessments saved for the authenticated user.
    """
    return AuthService.get_user_assessments(user["id"])


@app.get("/user/summary", tags=["Assessments"])
def get_user_summary(user: dict = Depends(get_current_user)):
    """
    Returns high-level metric summaries for the authenticated patient dashboard.
    """
    summary = AuthService.get_user_summary(user["id"])
    return {
        "user": user,
        "summary": summary
    }



# Serve Mobile App UI
app_dir = os.path.join(project_root, 'app')
if os.path.exists(app_dir):
    app.mount("/static", StaticFiles(directory=app_dir), name="static")

    @app.get("/", tags=["UI"])
    def read_root():
        return FileResponse(os.path.join(app_dir, "index.html"))

    @app.get("/style.css", tags=["UI"])
    def get_css():
        return FileResponse(os.path.join(app_dir, "style.css"))

    @app.get("/script.js", tags=["UI"])
    def get_js():
        return FileResponse(os.path.join(app_dir, "script.js"))

    @app.get("/global_model_weights.json", tags=["UI"])
    def get_weights():
        return FileResponse(os.path.join(app_dir, "global_model_weights.json"))

    @app.get("/scaler_params.json", tags=["UI"])
    def get_scaler():
        return FileResponse(os.path.join(app_dir, "scaler_params.json"))


if __name__ == '__main__':
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=False)
