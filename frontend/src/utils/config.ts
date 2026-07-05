import type { ConfigValue, SchemaField, TrainConfig } from "../types";

export function cloneConfig(config: TrainConfig): TrainConfig {
  return JSON.parse(JSON.stringify(config)) as TrainConfig;
}

export function valueToText(value: ConfigValue): string {
  if (value === null || value === undefined) return "";
  if (Array.isArray(value) || typeof value === "object") return JSON.stringify(value);
  return String(value);
}

export function parseFieldValue(field: SchemaField, raw: string, checked: boolean): ConfigValue {
  if (field.type === "boolean") return checked;
  const text = raw.trim();
  if (field.nullable && (text === "" || text.toLowerCase() === "null" || text.toLowerCase() === "none")) {
    return null;
  }
  if (field.type === "integer") return text === "" ? "" : Number.parseInt(text, 10);
  if (field.type === "number") return text === "" ? "" : Number(text);
  if (field.type === "list") {
    if (text === "" && field.nullable) return null;
    try {
      return JSON.parse(text) as ConfigValue;
    } catch {
      return raw;
    }
  }
  return raw;
}
