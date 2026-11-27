import { AlertTriangle, X } from "lucide-react";
import type { ReactNode } from "react";
import { useAnimatedNumber } from "./hooks/useAnimatedNumber";

export function InlineError({ message, onRetry, onDismiss }: {
  message: string | null; onRetry?: () => void; onDismiss?: () => void;
}) {
  if (!message) return null;
  return (
    <div className="alert-banner" role="alert">
      <AlertTriangle size={16} aria-hidden="true" />
      <span>{message}</span>
      {onRetry && <button type="button" className="btn" onClick={onRetry}>Retry</button>}
      {onDismiss && (
        <button type="button" className="btn icon-button" aria-label="Dismiss error" onClick={onDismiss}>
          <X size={14} />
        </button>
      )}
    </div>
  );
}

export function Disclosure({ id, open, children }: { id: string; open: boolean; children: ReactNode }) {
  return (
    <div className="disclosure-body" data-open={open} id={id} inert={!open} aria-hidden={!open}>
      <div className="disclosure-inner">{children}</div>
    </div>
  );
}

export function NumberReadout({ value, decimals = 0, slow = false }: {
  value: number; decimals?: number; slow?: boolean;
}) {
  const number = useAnimatedNumber(value, decimals, slow ? "slow" : "base");
  return number.toFixed(decimals);
}

export function PolicyOptions({ diagnostics = false }: { diagnostics?: boolean }) {
  return (
    <>
      <option value="none_raise">Reject registered special tokens</option>
      <option value="none">Treat as ordinary text</option>
      <option value="all">{diagnostics ? "Recognize the longest match" : "Recognize registered special tokens"}</option>
    </>
  );
}
