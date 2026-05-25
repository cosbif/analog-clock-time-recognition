import { useEffect, useRef, useState } from "react";

export default function CameraCapture({ onRecognize, loading }) {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const [stream, setStream] = useState(null);
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [error, setError] = useState("");

  useEffect(() => {
    if (videoRef.current && stream) {
      videoRef.current.srcObject = stream;
    }
  }, [stream]);

  useEffect(() => {
    return () => {
      if (stream) {
        stream.getTracks().forEach((track) => track.stop());
      }
    };
  }, [stream]);

  useEffect(() => {
    return () => {
      if (preview) {
        URL.revokeObjectURL(preview);
      }
    };
  }, [preview]);

  async function startCamera() {
    setError("");
    try {
      const nextStream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user" },
        audio: false,
      });
      setStream(nextStream);
    } catch {
      setError("Не удалось получить доступ к камере");
    }
  }

  function capture() {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas || !video.videoWidth || !video.videoHeight) {
      setError("Камера ещё не готова");
      return;
    }

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const context = canvas.getContext("2d");
    context.drawImage(video, 0, 0, canvas.width, canvas.height);

    canvas.toBlob(
      (blob) => {
        if (!blob) {
          setError("Не удалось сделать снимок");
          return;
        }

        if (preview) {
          URL.revokeObjectURL(preview);
        }

        const nextFile = new File([blob], `camera-${Date.now()}.jpg`, { type: "image/jpeg" });
        setFile(nextFile);
        setPreview(URL.createObjectURL(blob));
        setError("");
      },
      "image/jpeg",
      0.92,
    );
  }

  function handleRecognize() {
    if (file) {
      onRecognize(file);
    }
  }

  return (
    <section className="panel">
      <div className="panel__header">
        <h2>Камера MacBook</h2>
      </div>
      <div className="camera-actions">
        <button className="button button--secondary" type="button" onClick={startCamera}>
          Включить камеру
        </button>
        <button className="button button--secondary" type="button" onClick={capture} disabled={!stream}>
          Сделать снимок
        </button>
      </div>
      {error && <div className="alert alert--error">{error}</div>}
      {stream && (
        <div className="preview">
          <video ref={videoRef} autoPlay playsInline muted />
        </div>
      )}
      {preview && (
        <div className="preview">
          <img src={preview} alt="Снимок часов" />
        </div>
      )}
      <canvas ref={canvasRef} className="hidden-canvas" />
      <button className="button" type="button" onClick={handleRecognize} disabled={!file || loading}>
        {loading ? "Определение..." : "Определить время по снимку"}
      </button>
    </section>
  );
}
