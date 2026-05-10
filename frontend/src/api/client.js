import axios from "axios";

const BASE_URL = "http://localhost:8000";

const client = axios.create({
  baseURL: BASE_URL,
  timeout: 300000,
});

export function runModule(moduleName) {
  return client.post(`/run/${moduleName}`);
}

export function getResult(moduleName) {
  return client.get(`/results/${moduleName}`);
}

export function getHealth() {
  return client.get("/health");
}

export default client;
