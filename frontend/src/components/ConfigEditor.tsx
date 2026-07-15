import type { ConfigSchema, SchemaField, TrainConfig } from "../types";
import { booleanToChecked, cloneConfig, nullableBooleanToText, parseFieldValue, valueToText } from "../utils/config";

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

  function updateField(field: SchemaField, raw: string, checked?: boolean) {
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
          const helpId = `${id}-help`;
          const fieldError = errors[`${group.key}.${field.key}`];
          const isCheckbox = field.type === "boolean" && !field.nullable;
          return (
            <div className={isCheckbox ? "field boolean-field" : "field"} key={id}>
              {isCheckbox ? (
                <>
                  <input
                    aria-describedby={helpId}
                    id={id}
                    type="checkbox"
                    checked={booleanToChecked(value)}
                    onChange={(event) => updateField(field, "", event.currentTarget.checked)}
                  />
                  <label className="field-label" htmlFor={id}>
                    {field.label}
                  </label>
                </>
              ) : (
                <>
                  <label className="field-label" htmlFor={id}>
                    {field.label}
                  </label>
                  {field.type === "boolean" ? (
                    <select
                      aria-describedby={helpId}
                      id={id}
                      value={nullableBooleanToText(value)}
                      onChange={(event) => updateField(field, event.currentTarget.value)}
                    >
                      <option value="null">自动 (null)</option>
                      <option value="true">开启 (true)</option>
                      <option value="false">关闭 (false)</option>
                    </select>
                  ) : field.type === "list" ? (
                    <textarea
                      aria-describedby={helpId}
                      id={id}
                      value={valueToText(value)}
                      onChange={(event) => updateField(field, event.currentTarget.value)}
                    />
                  ) : (
                    <input
                      aria-describedby={helpId}
                      id={id}
                      type={field.type === "integer" || field.type === "number" ? "number" : "text"}
                      step={field.type === "integer" ? "1" : "any"}
                      value={valueToText(value)}
                      onChange={(event) => updateField(field, event.currentTarget.value)}
                    />
                  )}
                </>
              )}
              <span id={helpId} className={fieldError ? "field-help error" : "field-help"}>
                {fieldError || field.help || "\u00a0"}
              </span>
            </div>
          );
        })}
      </div>
    </section>
  );
}
