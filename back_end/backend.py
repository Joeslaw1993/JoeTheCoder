import os
import shutil
import requests
from bson import ObjectId
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pymongo import MongoClient
from fastapi.staticfiles import StaticFiles

app = FastAPI()

# Mount the static directory to expose the photos folder to HTTP requests. stash this for right now.
# app.mount("/photos", StaticFiles(directory="../photos"), name="photos")

# Match the Docker volume mount path directly inside the container
upload_directory = "/photos"
os.makedirs(upload_directory, exist_ok=True)

app.mount("/photos", StaticFiles(directory=upload_directory), name="photos")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

#setting up MongoDB connection using environment variables from docker-compose.yml
client = MongoClient(
    host=os.getenv("MONGO_HOST", "mongo-service"),
    port=int(os.getenv("MONGO_PORT", 27017)),
    username=os.getenv("MONGO_USER", "admin"),
    password=os.getenv("MONGO_PASS", "secretpassword"),
)



#making a directory for the uploaded files if it doesn't exist
#adding mongo connection and database selection
# upload_directory = "../photos"
# mongo_url = os.getenv("MONGO_URL", "mongodb://@mongodb:27017/")
# os.makedirs(upload_directory, exist_ok=True)

db = client["PHOTOS_DB"]
photos_collection = db["photos"]

#api endpoint to upload a file
@app.post("/photos")
async def upload_file(file: UploadFile = File(...)):
    try:
        file_location = os.path.join(upload_directory, file.filename)
        with open(file_location, "wb") as f:
            shutil.copyfileobj(file.file, f)

        # setting up the mongodb metadata
        photo_document = {
            "filename": file.filename,
            "filepath": f"/photos/{file.filename}",
            "content_type": file.content_type,
            "inferenced": False,
            "prediction": None
        }

        # Avoid duplicate documents for the same filename
        result = photos_collection.update_one(
            {"filename": file.filename},
            {"$set": photo_document},
            upsert=True
        )

        return {
            "filename": file.filename,
            "content_type": file.content_type,
            "message": "File uploaded and stored in database successfully"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# API endpoint to retrieve all photos for the frontend dropdown selector
@app.get("/photos")
async def get_all_photos():
    try:
        photos = []
        for doc in photos_collection.find():
            doc["_id"] = str(doc["_id"])  # Convert BSON ObjectId to JSON-safe string
            photos.append(doc)
        return photos
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# API endpoint to trigger inference on a selected photo
@app.post("/inference")
async def run_inference(payload: dict):
    INFERENCE_ENGINE_URL = os.getenv("INFERENCE_ENGINE_URL", "http://inference_engine:5000/predict")
    photo_identifier = payload.get("photo_id")
    if not photo_identifier:
        raise HTTPException(status_code=400, detail="Missing photo_id parameter")

    # Locate photo in MongoDB by ObjectId or filename
    query = {"filename": photo_identifier}
    if ObjectId.is_valid(photo_identifier):
        query = {"$or": [{"_id": ObjectId(photo_identifier)}, {"filename": photo_identifier}]}

    photo_doc = photos_collection.find_one(query)
    if not photo_doc:
        raise HTTPException(status_code=404, detail="Photo record not found in MongoDB")

    # Path to disk image on shared PV mount
    image_disk_path = os.path.join(upload_directory, photo_doc["filename"])
    # if not os.path.exists(image_disk_path):
    #     raise HTTPException(status_code=404, detail=f"Image file missing on disk: {image_disk_path}")

    # Forward prediction payload to Keras/TensorFlow inference container
    try:
        response = requests.post(
            INFERENCE_ENGINE_URL,
            json={"filepath": image_disk_path},
            timeout=10
        )
        if response.status_code != 200:
            raise HTTPException(status_code=500, detail=f"Inference engine error: {response.text}")

        inference_result = response.json()
        prediction_label = inference_result.get("prediction", "Unknown Class")

        # Update MongoDB document to reflect completed status and prediction
        photos_collection.update_one(
            {"_id": photo_doc["_id"]},
            {
                "$set": {
                    "inferenced": True,
                    "prediction": prediction_label
                }
            }
        )

        return {
            "status": "success",
            "filename": photo_doc["filename"],
            "prediction": prediction_label
        }

    except requests.exceptions.RequestException as req_err:
        raise HTTPException(status_code=503, detail=f"Failed to connect to inference pod: {str(req_err)}")