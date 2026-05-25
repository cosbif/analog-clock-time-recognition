import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";

import { api } from "../api/api.js";

export default function Register() {
  const navigate = useNavigate();
  const [form, setForm] = useState({ username: "", email: "", password: "" });
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  function handleChange(event) {
    setForm({ ...form, [event.target.name]: event.target.value });
  }

  async function handleSubmit(event) {
    event.preventDefault();
    setError("");
    setLoading(true);
    try {
      await api.register(form);
      navigate("/login");
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="auth-page">
      <section className="auth-card">
        <h1>Регистрация</h1>
        <form className="form" onSubmit={handleSubmit}>
          <label>
            Имя пользователя
            <input name="username" value={form.username} onChange={handleChange} required minLength={3} />
          </label>
          <label>
            Email
            <input name="email" type="email" value={form.email} onChange={handleChange} required />
          </label>
          <label>
            Пароль
            <input name="password" type="password" value={form.password} onChange={handleChange} required minLength={6} />
          </label>
          {error && <div className="alert alert--error">{error}</div>}
          <button className="button" type="submit" disabled={loading}>
            {loading ? "Создание..." : "Зарегистрироваться"}
          </button>
        </form>
        <p className="auth-link">
          Уже есть аккаунт? <Link to="/login">Войти</Link>
        </p>
      </section>
    </div>
  );
}
