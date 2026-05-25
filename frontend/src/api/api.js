const API_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";
const TOKEN_KEY = "clock_access_token";

function getToken() {
  return localStorage.getItem(TOKEN_KEY);
}

function setToken(token) {
  localStorage.setItem(TOKEN_KEY, token);
}

function clearToken() {
  localStorage.removeItem(TOKEN_KEY);
}

async function parseResponse(response) {
  if (response.status === 204) {
    return null;
  }

  let data = null;
  try {
    data = await response.json();
  } catch {
    data = null;
  }

  if (!response.ok) {
    throw new Error(data?.detail || "Ошибка запроса");
  }

  return data;
}

async function request(path, options = {}) {
  const headers = {
    ...(options.headers || {}),
  };

  const token = getToken();
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }

  const response = await fetch(`${API_URL}${path}`, {
    ...options,
    headers,
  });
  return parseResponse(response);
}

async function requestJson(path, method, body) {
  return request(path, {
    method,
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(body),
  });
}

async function recognize(path, file) {
  const formData = new FormData();
  formData.append("file", file);
  return request(path, {
    method: "POST",
    body: formData,
  });
}

function imageUrl(path) {
  if (!path) {
    return "";
  }
  if (path.startsWith("http")) {
    return path;
  }
  return `${API_URL}${path}`;
}

export const api = {
  API_URL,
  TOKEN_KEY,
  getToken,
  setToken,
  clearToken,
  imageUrl,
  register: (payload) => requestJson("/api/auth/register", "POST", payload),
  login: (payload) => requestJson("/api/auth/login", "POST", payload),
  me: () => request("/api/auth/me"),
  recognizeUpload: (file) => recognize("/api/recognition/upload", file),
  recognizeCamera: (file) => recognize("/api/recognition/camera", file),
  history: () => request("/api/recognition/history"),
  deleteRecognition: (id) => request(`/api/recognition/${id}`, { method: "DELETE" }),
};
