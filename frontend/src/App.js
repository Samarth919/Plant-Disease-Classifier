import React, { useState, useCallback, useEffect } from "react";
import axios from "axios";
import { useDropzone } from "react-dropzone";
import { FiUploadCloud } from "react-icons/fi";

const PLANTS = [
  { id: "potato", label: "Potato" },
  { id: "bell_pepper", label: "Bell Pepper" },
  { id: "tomato", label: "Tomato" },
];

function App() {
  const [selectedPlant, setSelectedPlant] = useState("potato");
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [isLoading, setIsLoading] = useState(false);

  useEffect(() => {
    if (!selectedFile) {
      setPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(selectedFile);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [selectedFile]);

  const onDrop = useCallback((acceptedFiles) => {
    if (acceptedFiles && acceptedFiles.length > 0) {
      setSelectedFile(acceptedFiles[0]);
      setResult(null);
      setError(null);
    }
  }, []);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: { "image/*": [] },
    maxFiles: 1,
  });

  const handlePlantChange = (plantId) => {
    setSelectedPlant(plantId);
    setResult(null);
    setError(null);
  };

  const handleSubmit = (event) => {
    event.preventDefault();
    predict(selectedPlant);
  };

  const switchAndPredict = (plantId) => {
    setSelectedPlant(plantId);
    predict(plantId);
  };

  const predict = async (plantId) => {
    if (!selectedFile) {
      setError("Please select an image file first.");
      return;
    }

    const formData = new FormData();
    formData.append("file", selectedFile);
    formData.append("plant", plantId);

    setIsLoading(true);
    setError(null);
    try {
      const response = await axios.post("http://127.0.0.1:8000/predict", formData, {
        headers: { "Content-Type": "multipart/form-data" },
      });
      setResult(response.data);
    } catch (err) {
      const detail = err.response?.data?.detail;
      setError(detail || "Error occurred while processing the image. Make sure the backend is running.");
    } finally {
      setIsLoading(false);
    }
  };

  const isHealthy = result?.class?.toLowerCase().includes("healthy");

  return (
    <div className="min-h-screen flex items-center justify-center bg-gradient-to-br from-emerald-500 via-teal-600 to-cyan-700 p-4">
      <div className="bg-white p-8 rounded-2xl shadow-2xl w-full max-w-lg">
        <h1 className="text-3xl font-bold text-gray-800 mb-2 text-center">
          Plant Disease Classifier
        </h1>
        <p className="text-sm text-gray-500 text-center mb-6">
          Select a crop and upload a leaf image to detect disease
        </p>

        <div className="grid grid-cols-3 gap-2 mb-6">
          {PLANTS.map((plant) => (
            <button
              key={plant.id}
              type="button"
              onClick={() => handlePlantChange(plant.id)}
              className={`py-2 px-3 rounded-lg text-sm font-semibold transition duration-200 ${
                selectedPlant === plant.id
                  ? "bg-emerald-600 text-white shadow-md"
                  : "bg-gray-100 text-gray-700 hover:bg-gray-200"
              }`}
            >
              {plant.label}
            </button>
          ))}
        </div>

        <div
          {...getRootProps()}
          className={`flex flex-col items-center w-full p-6 border-2 border-dashed rounded-xl transition duration-200 ${
            isDragActive ? "border-emerald-500 bg-emerald-50" : "border-gray-300 bg-gray-50 hover:bg-gray-100"
          } cursor-pointer`}
        >
          <input {...getInputProps()} />
          {previewUrl ? (
            <img
              src={previewUrl}
              alt="Selected leaf"
              className="max-h-48 rounded-lg object-contain mb-3 shadow"
            />
          ) : (
            <FiUploadCloud className="text-emerald-500 text-5xl mb-3" />
          )}
          {isDragActive ? (
            <p className="text-emerald-600 font-medium">Drop the leaf image here...</p>
          ) : (
            <p className="text-gray-500 text-sm text-center">
              Drag &amp; drop a leaf image here, or click to select one
            </p>
          )}
        </div>

        {selectedFile && (
          <p className="text-emerald-700 text-xs mt-2 text-center truncate">
            Selected: {selectedFile.name}
          </p>
        )}

        <form onSubmit={handleSubmit} className="flex flex-col items-center space-y-4 mt-6">
          <button
            type="submit"
            className={`w-full py-2.5 px-4 rounded-lg text-white font-semibold transition duration-300 ${
              isLoading ? "bg-gray-400 cursor-not-allowed" : "bg-emerald-600 hover:bg-emerald-700"
            }`}
            disabled={isLoading}
          >
            {isLoading ? "Analyzing..." : "Predict Disease"}
          </button>
        </form>

        {result?.mismatch && (
          <div className="mt-6 p-5 rounded-xl shadow-inner text-center bg-orange-100 text-orange-900">
            <p className="font-semibold">
              This looks like a {result.detected_label} leaf, not {result.plant}.
            </p>
            <button
              type="button"
              onClick={() => switchAndPredict(result.detected_plant)}
              className="mt-3 py-2 px-4 rounded-lg bg-orange-600 hover:bg-orange-700 text-white text-sm font-semibold transition duration-200"
            >
              Switch to {result.detected_label} and predict
            </button>
          </div>
        )}

        {result && !result.mismatch && (
          <div
            className={`mt-6 p-5 rounded-xl shadow-inner text-center ${
              isHealthy ? "bg-emerald-100 text-emerald-900" : "bg-amber-100 text-amber-900"
            }`}
          >
            <h2 className="text-xs uppercase tracking-wider font-semibold opacity-75 mb-1">
              {result.plant} Prediction
            </h2>
            <p className="text-xl font-bold">{result.class}</p>
            <p className="text-sm mt-1">
              Confidence:{" "}
              <span className="font-semibold">{(result.confidence * 100).toFixed(2)}%</span>
            </p>
          </div>
        )}

        {error && <p className="mt-4 text-center text-red-600 text-sm font-medium">{error}</p>}
      </div>
    </div>
  );
}

export default App;
