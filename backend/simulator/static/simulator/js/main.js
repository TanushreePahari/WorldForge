
/* =====================================
   WORLDFORGE - FRONTEND CONTROLS
   Connected to Django WorldEngine API
   Integrated with PyTorch AI Prediction
===================================== */

// DOM ELEMENTS

const imageInput = document.getElementById("environmentImage");
const previewImage = document.getElementById("previewImage");
const simulationImage = document.getElementById("simulationImage");
const predictionImage = document.getElementById("predictionImage");

const uploadMessage = document.getElementById("uploadMessage");
const emptyMessage = document.getElementById("emptyMessage");
const predictionEmptyMessage = document.getElementById("predictionEmptyMessage");

const simulationStatus = document.getElementById("simulationStatus");
const actionCount = document.getElementById("actionCount");
const actionHistory = document.getElementById("actionHistory");

const startButton = document.getElementById("startButton");
const stopButton = document.getElementById("stopButton");
const resetButton = document.getElementById("resetButton");


// =====================================
// SIMULATION STATE
// =====================================

let environmentUploaded = false;
let simulationRunning = false;
let totalActions = 0;
let previewObjectUrl = null;

// Keeps backend actions in the correct order.
let actionQueue = Promise.resolve();


// =====================================
// AI PREDICTION DISPLAY
// =====================================

function clearPrediction() {

    predictionImage.removeAttribute("src");
    predictionImage.style.display = "none";

    predictionEmptyMessage.style.display = "flex";
}


function displayPrediction(imageUrl) {

    if (!imageUrl) {
        clearPrediction();
        return;
    }

    predictionImage.src = imageUrl + "?t=" + Date.now();

    predictionImage.style.display = "block";
    predictionEmptyMessage.style.display = "none";
}


// =====================================
// API HELPER
// =====================================

async function sendActionRequest(url, formData = null) {

    const response = await fetch(url, {
        method: "POST",
        body: formData
    });

    const result = await response.json();

    if (!response.ok) {
        throw new Error(result.error || "Server request failed.");
    }

    return result;
}


// =====================================
// IMAGE UPLOAD
// =====================================

imageInput.addEventListener("change", async function () {

    const file = imageInput.files[0];

    if (!file) return;

    const allowedTypes = ["image/jpeg", "image/png"];

    if (!allowedTypes.includes(file.type)) {
        uploadMessage.textContent = "Please select a JPG or PNG image.";
        imageInput.value = "";
        return;
    }

    if (file.size > 10 * 1024 * 1024) {
        uploadMessage.textContent = "Image must be smaller than 10 MB.";
        imageInput.value = "";
        return;
    }

    simulationRunning = false;
    environmentUploaded = false;

    // Wait for previously queued actions before replacing environment.
    await actionQueue;

    clearPrediction();

    simulationStatus.textContent = "Uploading";

    // Show local image preview.

    if (previewObjectUrl) {
        URL.revokeObjectURL(previewObjectUrl);
    }

    previewObjectUrl = URL.createObjectURL(file);

    previewImage.src = previewObjectUrl;
    previewImage.style.display = "block";

    simulationImage.src = previewObjectUrl;
    simulationImage.style.display = "block";

    emptyMessage.style.display = "none";

    uploadMessage.textContent = "Uploading " + file.name + "...";

    const formData = new FormData();
    formData.append("image", file);

    try {

        await sendActionRequest(
            "/api/upload/",
            formData
        );

        environmentUploaded = true;
        totalActions = 0;

        actionCount.textContent = "0";

        simulationStatus.textContent = "Idle";

        uploadMessage.textContent =
            "Upload successful: " + file.name;

        actionHistory.innerHTML = "";

        addHistory("Environment uploaded successfully");

    } catch (error) {

        environmentUploaded = false;

        simulationStatus.textContent = "Error";

        uploadMessage.textContent = error.message;

        addHistory("Upload failed: " + error.message);

    }

});


// =====================================
// START SIMULATION
// =====================================

startButton.addEventListener("click", function () {

    if (!environmentUploaded) {
        alert("Please upload an environment image first.");
        return;
    }

    if (simulationRunning) return;

    simulationRunning = true;

    simulationStatus.textContent = "Running";

    addHistory("Simulation started");

});


// =====================================
// STOP SIMULATION
// =====================================

stopButton.addEventListener("click", function () {

    if (!simulationRunning) return;

    simulationRunning = false;

    simulationStatus.textContent = "Stopped";

    addHistory("Simulation stopped");

});


// =====================================
// PROCESS ACTION USING DJANGO + AI
// =====================================

function performAction(action) {

    if (!simulationRunning || !environmentUploaded) {
        return;
    }

    if (!["W", "A", "S", "D", "E"].includes(action)) {
        return;
    }

    // Process actions one at a time.

    actionQueue = actionQueue.then(async function () {

        // Ignore queued actions if simulation was stopped.

        if (!simulationRunning || !environmentUploaded) {
            return;
        }

        const formData = new FormData();

        formData.append("action", action);

        try {

            const result = await sendActionRequest(
                "/api/action/",
                formData
            );

            // Display actual WorldEngine frame.

            simulationImage.src =
                result.frame_url + "?t=" + Date.now();

            simulationImage.style.display = "block";

            emptyMessage.style.display = "none";

            // Display AI predicted frame separately.

            if (result.predicted_frame_url) {

                displayPrediction(
                    result.predicted_frame_url
                );

            } else {

                clearPrediction();

                if (result.prediction_error) {
                    addHistory(
                        "AI prediction unavailable: " +
                        result.prediction_error
                    );
                }

            }

            // Update backend action count.

            totalActions = result.action_count;

            actionCount.textContent = totalActions;

            addHistory("Action processed: " + action);

            console.log("WorldForge Engine:", result);

        } catch (error) {

            addHistory("Action failed: " + error.message);

            console.error("WorldForge API Error:", error);

            simulationRunning = false;

            simulationStatus.textContent = "Error";

        }

    });

}


// =====================================
// KEYBOARD CONTROLS
// =====================================

document.addEventListener("keydown", function (event) {

    const action = event.key.toUpperCase();

    if (["W", "A", "S", "D", "E"].includes(action)) {

        if (event.repeat) return;

        event.preventDefault();

        performAction(action);

    }

});


// =====================================
// ON-SCREEN KEYBOARD BUTTONS
// =====================================

document.querySelectorAll("[data-action]").forEach(button => {

    button.addEventListener("click", function () {

        const action = button.dataset.action.toUpperCase();

        performAction(action);

    });

});


// =====================================
// RESET SIMULATION
// =====================================

resetButton.addEventListener("click", async function () {

    if (!environmentUploaded) {

        simulationRunning = false;

        totalActions = 0;

        actionCount.textContent = "0";

        simulationStatus.textContent = "Idle";

        clearPrediction();

        addHistory("Simulation reset");

        return;
    }

    simulationRunning = false;

    simulationStatus.textContent = "Resetting";

    try {

        // Wait for any already-running action.

        await actionQueue;

        const result = await sendActionRequest(
            "/api/reset/"
        );

        totalActions = 0;

        actionCount.textContent = "0";

        simulationImage.src =
            result.frame_url + "?t=" + Date.now();

        simulationImage.style.display = "block";

        emptyMessage.style.display = "none";

        // Clear old AI prediction after reset.

        clearPrediction();

        simulationStatus.textContent = "Idle";

        addHistory("Simulation reset successfully");

    } catch (error) {

        simulationStatus.textContent = "Error";

        addHistory("Reset failed: " + error.message);

        console.error("WorldForge Reset Error:", error);

    }

});


// =====================================
// ACTION HISTORY
// =====================================

function addHistory(message) {

    const item = document.createElement("li");

    const time = new Date().toLocaleTimeString();

    item.textContent = time + " — " + message;

    actionHistory.prepend(item);

    // Keep latest 20 actions.

    while (actionHistory.children.length > 20) {

        actionHistory.removeChild(
            actionHistory.lastElementChild
        );

    }

}


// =====================================
// INITIALIZATION
// =====================================

simulationStatus.textContent = "Idle";

actionCount.textContent = "0";

clearPrediction();

console.log(
    "WorldForge frontend connected to Django API and AI Prediction!"
);
