export type ConfigValue = string | number | boolean | null | ConfigValue[] | { [key: string]: ConfigValue };

export type TrainConfig = {
  paths: Record<string, ConfigValue>;
  data: Record<string, ConfigValue>;
  optimizer: Record<string, ConfigValue>;
  edm: Record<string, ConfigValue>;
  model: Record<string, ConfigValue>;
  conditioning: Record<string, ConfigValue>;
  runtime: Record<string, ConfigValue>;
  outputs: Record<string, ConfigValue>;
};

export type SchemaField = {
  key: string;
  label: string;
  type: "string" | "number" | "integer" | "boolean" | "list";
  nullable?: boolean;
  help?: string;
  default?: ConfigValue;
};

export type SchemaGroup = {
  key: keyof TrainConfig;
  title: string;
  fields: SchemaField[];
};

export type ConfigSchema = {
  groups: SchemaGroup[];
};

export type Artifact = {
  name: string;
  path: string;
  size: number;
  modified_at: number;
  kind: "samples" | "checkpoints";
};

export type RunStatus =
  | "running"
  | "stopping"
  | "stopped"
  | "finished"
  | "failed"
  | "interrupted"
  | "orphaned";

export type RunRecord = {
  run_id: string;
  status: RunStatus;
  pid: number | null;
  exit_code: number | null;
  error: string | null;
  created_at: number;
  updated_at: number;
  output_dir: string;
  config_path: string;
  log_path: string;
  event_path: string;
  config: TrainConfig;
  latest_metrics: Record<string, ConfigValue> | null;
  latest_sample: string | null;
  log_tail: string;
  artifacts: {
    samples: Artifact[];
    checkpoints: Artifact[];
  };
};

export type MetricRecord = Record<string, ConfigValue>;

export type RunEvent = {
  time: number;
  type: string;
  step?: number;
  payload: Record<string, ConfigValue>;
};

export type SampleRequest =
  | {
      mode: "full_image";
      prompt: string;
      guidance_scale: number;
    }
  | {
      mode: "mosaic_2x2";
      prompts: [string, string, string, string];
      guidance_scale: number;
    };
