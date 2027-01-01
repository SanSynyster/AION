import React from "react";
import ReactDOM from "react-dom/client";
import App from "./studio/App";
import "./studio/styles.css";

const root = document.getElementById("root");
if (!root) throw new Error("Missing #root mount element");

ReactDOM.createRoot(root).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);
