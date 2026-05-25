import { useState } from "react";

import { api } from "../api/api.js";
import CameraCapture from "../components/CameraCapture.jsx";
import ImageUpload from "../components/ImageUpload.jsx";

export default function Home() {
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [uploadLoading, setUploadLoading] = useState(false);
  const [cameraLoading, setCameraLoading] = useState(false);

  async function runRecognition(file, source) {
    setError("");
    setResult(null);
    const isCamera = source === "camera";
    if (isCamera) {
      setCameraLoading(true);
    } else {
      setUploadLoading(true);
    }

    try {
      const data = isCamera ? await api.recognizeCamera(file) : await api.recognizeUpload(file);
      setResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setUploadLoading(false);
      setCameraLoading(false);
    }
  }

  return (
    <div className="page">
      <section className="page-header">
        <h1>Определение времени по аналоговым часам</h1>
      </section>

      <div className="recognition-grid">
        <ImageUpload onRecognize={(file) => runRecognition(file, "upload")} loading={uploadLoading} />
        <CameraCapture onRecognize={(file) => runRecognition(file, "camera")} loading={cameraLoading} />
      </div>

      <section className="result-panel">
        <h2>Результат</h2>
        {result && (
          <div className="time-result">
            <span>{result.predicted_time}</span>
            <small>{new Date(result.created_at).toLocaleString("ru-RU")}</small>
          </div>
        )}
        {error && <div className="alert alert--error">{error}</div>}
        {!result && !error && <div className="muted">Результат появится после распознавания.</div>}
      </section>
    </div>
  );
}
