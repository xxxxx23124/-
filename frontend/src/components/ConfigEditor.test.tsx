import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { ConfigSchema, TrainConfig } from "../types";
import { ConfigEditor } from "./ConfigEditor";

const DEFAULT_CONFIG: TrainConfig = {
  paths: {},
  data: {},
  optimizer: { adamw_foreach: false },
  edm: {},
  model: {},
  conditioning: {},
  runtime: {
    allow_tf32: true,
    channels_last: true,
    torch_compile: false,
    compile_fullgraph: false,
    compile_dynamic: null,
    compile_require_cuda: true,
    compile_disable_on_windows: true,
    compile_suppress_errors: false,
    compile_fallback_to_eager: false,
    compile_warn_on_skip: true,
    profile_timing: false,
  },
  outputs: {},
};

const SCHEMA: ConfigSchema = {
  groups: [
    {
      key: "optimizer",
      title: "优化器和学习率",
      fields: [
        {
          key: "adamw_foreach",
          label: "adamw_foreach",
          type: "boolean",
          nullable: true,
          help: "null lets PyTorch decide.",
          default: false,
        },
      ],
    },
    {
      key: "runtime",
      title: "运行时",
      fields: [
        { key: "allow_tf32", label: "allow_tf32", type: "boolean", help: "TF32 help.", default: true },
        { key: "channels_last", label: "channels_last", type: "boolean", default: true },
        { key: "torch_compile", label: "torch_compile", type: "boolean", default: false },
        { key: "compile_fullgraph", label: "compile_fullgraph", type: "boolean", default: false },
        { key: "compile_dynamic", label: "compile_dynamic", type: "boolean", nullable: true, default: null },
        { key: "compile_require_cuda", label: "compile_require_cuda", type: "boolean", default: true },
        {
          key: "compile_disable_on_windows",
          label: "compile_disable_on_windows",
          type: "boolean",
          default: true,
        },
        { key: "compile_suppress_errors", label: "compile_suppress_errors", type: "boolean", default: false },
        {
          key: "compile_fallback_to_eager",
          label: "compile_fallback_to_eager",
          type: "boolean",
          default: false,
        },
        { key: "compile_warn_on_skip", label: "compile_warn_on_skip", type: "boolean", default: true },
        { key: "profile_timing", label: "profile_timing", type: "boolean", default: false },
      ],
    },
  ],
};

function renderEditor(
  activeGroup: keyof TrainConfig,
  config: TrainConfig = DEFAULT_CONFIG,
  onChange = vi.fn(),
) {
  return {
    onChange,
    ...render(
      <ConfigEditor
        schema={SCHEMA}
        config={config}
        activeGroup={activeGroup}
        errors={{}}
        onActiveGroup={() => undefined}
        onChange={onChange}
      />,
    ),
  };
}

describe("ConfigEditor boolean fields", () => {
  it("renders each runtime checkbox with its exact accessible name and default value", () => {
    renderEditor("runtime");

    const expected = {
      allow_tf32: true,
      channels_last: true,
      torch_compile: false,
      compile_fullgraph: false,
      compile_require_cuda: true,
      compile_disable_on_windows: true,
      compile_suppress_errors: false,
      compile_fallback_to_eager: false,
      compile_warn_on_skip: true,
      profile_timing: false,
    };

    for (const [name, checked] of Object.entries(expected)) {
      const checkbox = screen.getByRole("checkbox", { name }) as HTMLInputElement;
      expect(checkbox.checked).toBe(checked);
    }
    expect(screen.queryByRole("checkbox", { name: "allow_tf32 TF32 help." })).toBeNull();
    expect(screen.queryByRole("checkbox", { name: "compile_dynamic" })).toBeNull();
  });

  it("keeps nullable booleans distinct and writes null, true, and false values", () => {
    const onChange = vi.fn();
    const view = renderEditor("runtime", DEFAULT_CONFIG, onChange);
    let select = screen.getByRole("combobox", { name: "compile_dynamic" }) as HTMLSelectElement;
    expect(select.value).toBe("null");

    fireEvent.change(select, { target: { value: "true" } });
    const enabled = onChange.mock.calls.at(-1)?.[0] as TrainConfig;
    expect(enabled.runtime.compile_dynamic).toBe(true);
    view.rerender(
      <ConfigEditor
        schema={SCHEMA}
        config={enabled}
        activeGroup="runtime"
        errors={{}}
        onActiveGroup={() => undefined}
        onChange={onChange}
      />,
    );

    select = screen.getByRole("combobox", { name: "compile_dynamic" }) as HTMLSelectElement;
    fireEvent.change(select, { target: { value: "false" } });
    const disabled = onChange.mock.calls.at(-1)?.[0] as TrainConfig;
    expect(disabled.runtime.compile_dynamic).toBe(false);

    view.rerender(
      <ConfigEditor
        schema={SCHEMA}
        config={disabled}
        activeGroup="runtime"
        errors={{}}
        onActiveGroup={() => undefined}
        onChange={onChange}
      />,
    );
    select = screen.getByRole("combobox", { name: "compile_dynamic" }) as HTMLSelectElement;
    fireEvent.change(select, { target: { value: "null" } });
    const automatic = onChange.mock.calls.at(-1)?.[0] as TrainConfig;
    expect(automatic.runtime.compile_dynamic).toBeNull();
  });

  it("shows false nullable defaults as disabled rather than automatic", () => {
    renderEditor("optimizer");
    const select = screen.getByRole("combobox", { name: "adamw_foreach" }) as HTMLSelectElement;
    expect(select.value).toBe("false");
    expect(select.selectedOptions[0]?.textContent).toBe("关闭 (false)");
  });

  it("resets torch_compile when the controlled config is reloaded", () => {
    const enabled: TrainConfig = {
      ...DEFAULT_CONFIG,
      runtime: { ...DEFAULT_CONFIG.runtime, torch_compile: true },
    };
    const view = renderEditor("runtime", enabled);
    expect((screen.getByRole("checkbox", { name: "torch_compile" }) as HTMLInputElement).checked).toBe(true);

    view.rerender(
      <ConfigEditor
        schema={SCHEMA}
        config={DEFAULT_CONFIG}
        activeGroup="runtime"
        errors={{}}
        onActiveGroup={() => undefined}
        onChange={() => undefined}
      />,
    );
    expect((screen.getByRole("checkbox", { name: "torch_compile" }) as HTMLInputElement).checked).toBe(false);
  });
});
