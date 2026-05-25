import { useEffect, useState } from "react";

export default function ImageUpload({ onRecognize, loading }) {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");

  useEffect(() => {
    return () => {
      if (preview) {
        URL.revokeObjectURL(preview);
      }
    };
  }, [preview]);

  function handleChange(event) {
    const selectedFile = event.target.files?.[0] || null;
    setFile(selectedFile);

    if (preview) {
      URL.revokeObjectURL(preview);
    }

    setPreview(selectedFile ? URL.createObjectURL(selectedFile) : "");
  }

  function handleRecognize() {
    if (file) {
      onRecognize(file);
    }
  }

  return (
    <section className="panel">
      <div className="panel__header">
        <h2>Загрузка изображения</h2>
      </div>
      <div className="form-row">
        <input className="file-input" type="file" accept="image/*" onChange={handleChange} />
      </div>
      {preview && (
        <div className="preview">
          <img src={preview} alt="Выбранные часы" />
        </div>
      )}
      <button className="button" type="button" onClick={handleRecognize} disabled={!file || loading}>
        {loading ? "Определение..." : "Определить время"}
      </button>
    </section>
  );
}
