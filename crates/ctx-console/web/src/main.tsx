import { render } from "preact";
import { boot } from "./actions";
import { App } from "./app";
import "./style.css";

const root = document.getElementById("app");
if (root) render(<App />, root);
void boot();
