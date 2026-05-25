import { NavLink, useNavigate } from "react-router-dom";

export default function Navbar({ token, onLogout }) {
  const navigate = useNavigate();

  function handleLogout() {
    onLogout();
    navigate("/login");
  }

  return (
    <header className="navbar">
      <div className="navbar__inner">
        <NavLink className="navbar__brand" to="/">
          Analog Clock CV
        </NavLink>
        <nav className="navbar__links">
          {token ? (
            <>
              <NavLink to="/" className="navbar__link">
                Главная
              </NavLink>
              <NavLink to="/history" className="navbar__link">
                История
              </NavLink>
              <button className="button button--ghost" type="button" onClick={handleLogout}>
                Выйти
              </button>
            </>
          ) : (
            <>
              <NavLink to="/login" className="navbar__link">
                Вход
              </NavLink>
              <NavLink to="/register" className="navbar__link">
                Регистрация
              </NavLink>
            </>
          )}
        </nav>
      </div>
    </header>
  );
}
