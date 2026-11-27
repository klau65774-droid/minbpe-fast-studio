import { useEffect, useRef, useState } from "react";
import { requestErrorMessage } from "../api";

type ActionState<T> = {
  pending: boolean;
  result: T | null;
  error: string | null;
};

export function useRequestAction<Input, Output>(
  request: (input: Input, signal: AbortSignal) => Promise<Output>,
  fallback: string,
) {
  const current = useRef<AbortController | null>(null);
  const [state, setState] = useState<ActionState<Output>>({
    pending: false, result: null, error: null,
  });

  useEffect(() => () => current.current?.abort(), []);

  function reset() {
    current.current?.abort();
    current.current = null;
    setState({ pending: false, result: null, error: null });
  }

  async function run(input: Input) {
    current.current?.abort();
    const controller = new AbortController();
    current.current = controller;
    setState({ pending: true, result: null, error: null });
    try {
      const result = await request(input, controller.signal);
      if (!controller.signal.aborted) setState({ pending: false, result, error: null });
    } catch (error) {
      if (!controller.signal.aborted) {
        setState({ pending: false, result: null, error: requestErrorMessage(error, fallback) });
      }
    } finally {
      if (current.current === controller) current.current = null;
    }
  }

  return { ...state, run, reset };
}
