import type { ConfigValue, SchemaField, TrainConfig } from "../types";

export function cloneConfig(config: TrainConfig): TrainConfig {
  return JSON.parse(JSON.stringify(config)) as TrainConfig;
}

export function valueToText(value: ConfigValue): string {
  if (value === null || value === undefined) return "";
  if (Array.isArray(value) || typeof value === "object") return JSON.stringify(value);
  return String(value);
}

export function booleanToChecked(value: ConfigValue): boolean {
  if (typeof value !== "boolean") throw new TypeError("Boolean config fields must contain true or false.");
  return value;
}

export function nullableBooleanToText(value: ConfigValue): "null" | "true" | "false" {
  if (value === null) return "null";
  if (value === true) return "true";
  if (value === false) return "false";
  throw new TypeError("Nullable boolean config fields must contain null, true, or false.");
}

export function parseFieldValue(field: SchemaField, raw: string, checked?: boolean): ConfigValue {
  if (field.type === "boolean") {
    if (field.nullable && checked === undefined) {
      if (raw === "null") return null;
      if (raw === "true") return true;
      if (raw === "false") return false;
      throw new TypeError(`Unsupported nullable boolean value: ${raw}`);
    }
    if (checked === undefined) throw new TypeError("Checkbox fields require an explicit checked state.");
    return checked;
  }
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
