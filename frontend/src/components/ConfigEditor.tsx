import type { ConfigSchema, SchemaField, TrainConfig } from "../types";
import { cloneConfig, parseFieldValue, valueToText } from "../utils/config";

export function ConfigEditor({
  schema,
  config,
  activeGroup,
  errors,
  onActiveGroup,
  onChange,
}: {
  schema: ConfigSchema;
  config: TrainConfig;
  activeGroup: keyof TrainConfig;
  errors: Record<string, string>;
  onActiveGroup: (group: keyof TrainConfig) => void;
  onChange: (config: TrainConfig) => void;
}) {
  const group = schema.groups.find((item) => item.key === activeGroup) ?? schema.groups[0];

  function updateField(field: SchemaField, raw: string, checked = false) {
    const next = cloneConfig(config);
    next[group.key][field.key] = parseFieldValue(field, raw, checked);
    onChange(next);
  }

  return (
    <section className="panel config-editor">
      <div className="panel-heading">
        <h2>配置</h2>
        <div className="tabs" role="tablist">
          {schema.groups.map((item) => (
            <button
              key={item.key}
              className={item.key === activeGroup ? "tab active" : "tab"}
              type="button"
              onClick={() => onActiveGroup(item.key)}
            >
              {item.title}
            </button>
          ))}
        </div>
      </div>
      <div className="field-grid">
        {group.fields.map((field) => {
          const value = config[group.key][field.key];
          const id = `${group.key}-${field.key}`;
          const fieldError = errors[`${group.key}.${field.key}`];
          return (
            <label className={field.type === "boolean" ? "field boolean-field" : "field"} key={id} htmlFor={id}>
              <span className="field-label">{field.label}</span>
              {field.type === "boolean" ? (
                <input
                  id={id}
                  type="checkbox"
                  checked={Boolean(value)}
                  onChange={(event) => updateField(field, "", event.currentTarget.checked)}
                />
              ) : field.type === "list" ? (
                <textarea id={id} value={valueToText(value)} onChange={(event) => updateField(field, event.currentTarget.value)} />
              ) : (
                <input
                  id={id}
                  type={field.type === "integer" || field.type === "number" ? "number" : "text"}
                  step={field.type === "integer" ? "1" : "any"}
                  value={valueToText(value)}
                  onChange={(event) => updateField(field, event.currentTarget.value)}
                />
              )}
              <span className={fieldError ? "field-help error" : "field-help"}>{fieldError || field.help || "\u00a0"}</span>
            </label>
          );
        })}
      </div>
    </section>
  );
}
