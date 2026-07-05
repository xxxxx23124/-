import { LoaderCircle } from "lucide-react";

export function ToolbarButton({
  title,
  onClick,
  disabled,
  busy,
  children,
}: {
  title: string;
  onClick: () => void;
  disabled?: boolean;
  busy?: boolean;
  children: React.ReactNode;
}) {
  return (
    <button className="icon-button" type="button" title={title} aria-label={title} onClick={onClick} disabled={disabled || busy}>
      {busy ? <LoaderCircle className="spin" size={17} /> : children}
    </button>
  );
}
