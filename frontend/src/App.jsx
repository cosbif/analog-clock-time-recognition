import { Navigate, Route, Routes } from "react-router-dom";
import { useState } from "react";

import Navbar from "./components/Navbar.jsx";
import History from "./pages/History.jsx";
import Home from "./pages/Home.jsx";
import Login from "./pages/Login.jsx";
import Register from "./pages/Register.jsx";
import { api } from "./api/api.js";

function ProtectedRoute({ token, children }) {
  if (!token) {
    return <Navigate to="/login" replace />;
  }
  return children;
}

export default function App() {
  const [token, setToken] = useState(api.getToken());

  function handleLogin(nextToken) {
    api.setToken(nextToken);
    setToken(nextToken);
  }

  function handleLogout() {
    api.clearToken();
    setToken(null);
  }

  return (
    <div className="app">
      <Navbar token={token} onLogout={handleLogout} />
      <main className="main">
        <Routes>
          <Route path="/login" element={<Login onLogin={handleLogin} />} />
          <Route path="/register" element={<Register />} />
          <Route
            path="/"
            element={
              <ProtectedRoute token={token}>
                <Home />
              </ProtectedRoute>
            }
          />
          <Route
            path="/history"
            element={
              <ProtectedRoute token={token}>
                <History />
              </ProtectedRoute>
            }
          />
          <Route path="*" element={<Navigate to={token ? "/" : "/login"} replace />} />
        </Routes>
      </main>
    </div>
  );
}
