// console.log("Haiiiiiii");

//setting up the API URL for the backend
const apiUrl = "http://localhost:8000";

//displaying the selected image in the photo field
document.addEventListener('DOMContentLoaded', () => {
    const fileInput = document.querySelector('input[type="file"]');
    const photoField = document.getElementById('photo_field');

    if(fileInput && photoField) {
        fileInput.addEventListener('change', function(event) {
            //getting the first selected file
            const file = event.target.files[0];
            //console.log(event);
            //checking to see if the file was selected and is an image
            if(file && file.type.startsWith('image/')) {
                const reader = new FileReader();

                reader.onload = function(e) {
                    photoField.style.backgroundImage = `url('${e.target.result}')`;
                };

                reader.readAsDataURL(file);
            }
        })
    }

    //here we are making a call to the backend to get the list of photos and populate the dropdown
    fetchPhotoDropdown();
})

// function to handle the form submission
async function uploadImage(event) {

    if (event) {
        event.preventDefault();
    }

    const fileInput = document.querySelector('input[type="file"]');
    const file = fileInput.files[0];

    // const statusText = document.getElementById('status');
    if (!file) {
        alert("Please select an image file first.");
        return;
    }

    //const file = input.files[0];
    const formData = new FormData();
    formData.append('file', file);

    // Sending the image to the backend
    try {
        const response = await fetch('http://localhost:8000/photos', {
            method: 'POST',
            body: formData
        });

        // getting the result!
        const result = await response.json();
        console.log(result);

        //possibly add the possibility of blanking out the file input and photo field after a successful upload

        //refreshing the dropdown with newly uploaded image
        fetchPhotoDropdown();
        // statusText.textContent = result.message;
    } catch (error) {
        console.error("Error uploading image:", error);
    }
}

async function fetchPhotoDropdown() {
    const select = document.getElementById('photoSelect');
    select.innerHTML = '<option value="">-- Select an Image --</option>';

    try {
        const response = await fetch(`http://localhost:8000/photos`);
        if (!response.ok) throw new Error("Failed to load photo list");

        const photos = await response.json();

        //assigning attributes to the option elements for each photo, including filename, filepath, inferenced status, and prediction
        photos.forEach(photo => {
            const option = document.createElement('option');
            option.value = photo.filename;
            option.dataset.filename = photo.filename;
            option.dataset.filepath = photo.filepath || `/photos/${photo.filename}`;
            option.dataset.inferenced = photo.inferenced || photo.is_inferenced || false;
            option.dataset.prediction = photo.prediction || photo.label || 'N/A';
            
            option.textContent = photo.filename;
            select.appendChild(option);
        });
    } catch (error) {
        console.error("Error fetching photo list from MongoDB:", error);
    }
}

// Update right-container image preview and metadata display when option selected
function loadSelectedPhotoDetails() {
    const select = document.getElementById('photoSelect');
    const previewField = document.getElementById('preview_field');
    const infoFilename = document.getElementById('info_filename');
    const infoStatus = document.getElementById('info_status');
    const infoPrediction = document.getElementById('info_prediction');

    const selectedOption = select.options[select.selectedIndex];

    if (!selectedOption.value) {
        previewField.style.backgroundImage = 'none';
        infoFilename.textContent = '-';
        infoStatus.textContent = 'Not Inferenced';
        infoPrediction.textContent = '-';
        return;
    }

    const filename = selectedOption.dataset.filename;
    const filepath = selectedOption.dataset.filepath;
    const isInferenced = selectedOption.dataset.inferenced === 'true';
    const prediction = selectedOption.dataset.prediction;

    // Render photo preview from server with some debugging logs
    // console.log(filename);
    // console.log(filepath);
    const imageUrl = "http://localhost:8000/photos/" + filename; // Adjust this URL based on your backend route
    previewField.style.backgroundImage = `url('${imageUrl}')`;

    // assigning the filename, inferenced status, and prediction to the right-container metadata display
    infoFilename.textContent = filename;
    
    if (isInferenced) {
        infoStatus.textContent = 'Inferenced';
        infoPrediction.textContent = prediction;
    } else {
        infoStatus.textContent = 'Pending Inference';
        infoPrediction.textContent = 'None';
    }
}

// Function to send selected photo to the inference engine via FastAPI backend
async function inferencePhoto() {
    const select = document.getElementById('photoSelect');
    const selectedOption = select.options[select.selectedIndex];

    //validating that an image is selected before sending it to the inference engine
    if (!selectedOption || !selectedOption.value) {
        alert("Please select an image from the dropdown first.");
        return;
    }

    const photoId = selectedOption.value; 
    const infoStatus = document.getElementById('info_status');
    const infoPrediction = document.getElementById('info_prediction');

    try {
        const response = await fetch(`http://localhost:8000/inference`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ photo_id: photoId })
        });

        if (!response.ok) {
            throw new Error(`Inference failed with status: ${response.status}`);
        }

        const data = await response.json();

        //for debugging purposes, log the inference output to the console
        console.log("Inference output:", data);

        // Update UI with model prediction results
        infoStatus.textContent = 'Inferenced';
        infoPrediction.textContent = data.label || data.prediction || 'Unknown Class';

        // Update option dataset attributes in place so UI stays in sync
        selectedOption.dataset.inferenced = 'true';
        selectedOption.dataset.prediction = data.label || data.prediction;

        // Refreshing the dropdown menu
        await fetchPhotoDropdown();
        
        // Re-select the same item after dropdown refresh
        select.value = photoId;

    } catch (error) {
        console.error("Error triggering inference:", error);
        alert("Failed to run inference on the selected photo.");
        infoStatus.textContent = 'Pending Inference';
    }
}