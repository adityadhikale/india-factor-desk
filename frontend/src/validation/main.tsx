import "../theme-init";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "../styles/fonts.css";
import "../styles/tokens.css";
import "./validation.css";
import { ValidationPage } from "./ValidationPage";

/** Entry of the public validation page (`/validation`, `frontend/validation.html`). */
const root = document.getElementById("root");
if (!root) throw new Error("Missing #root element");

createRoot(root).render(
  <StrictMode>
    <ValidationPage />
  </StrictMode>,
);
