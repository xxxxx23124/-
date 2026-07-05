import type { ConfigSchema, TrainConfig } from "../types";
import { ConfigEditor } from "../components/ConfigEditor";

export function ConfigView({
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
  return <ConfigEditor schema={schema} config={config} activeGroup={activeGroup} errors={errors} onActiveGroup={onActiveGroup} onChange={onChange} />;
}
