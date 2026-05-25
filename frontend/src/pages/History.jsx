import { useEffect, useState } from "react";

import { api } from "../api/api.js";

export default function History() {
  const [items, setItems] = useState([]);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let active = true;

    async function loadHistory() {
      setLoading(true);
      setError("");
      try {
        const data = await api.history();
        if (active) {
          setItems(data);
        }
      } catch (err) {
        if (active) {
          setError(err.message);
        }
      } finally {
        if (active) {
          setLoading(false);
        }
      }
    }

    loadHistory();
    return () => {
      active = false;
    };
  }, []);

  async function handleDelete(id) {
    setError("");
    try {
      await api.deleteRecognition(id);
      setItems((current) => current.filter((item) => item.id !== id));
    } catch (err) {
      setError(err.message);
    }
  }

  return (
    <div className="page">
      <section className="page-header">
        <h1>История распознаваний</h1>
      </section>

      {error && <div className="alert alert--error">{error}</div>}
      {loading && <div className="muted">Загрузка истории...</div>}
      {!loading && items.length === 0 && <div className="muted">История пока пуста.</div>}

      <div className="history-list">
        {items.map((item) => (
          <article className="history-card" key={item.id}>
            <img src={api.imageUrl(item.image_url)} alt="Часы" />
            <div className="history-card__body">
              <div className="history-card__time">{item.predicted_time}</div>
              <div className="history-card__date">{new Date(item.created_at).toLocaleString("ru-RU")}</div>
              <button className="button button--danger" type="button" onClick={() => handleDelete(item.id)}>
                Удалить
              </button>
            </div>
          </article>
        ))}
      </div>
    </div>
  );
}
