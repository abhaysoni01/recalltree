export class RequestFailure extends Error {
  constructor(public kind: 'connection' | 'invalid' | 'server' | 'missing' | 'private', public status?: number) {
    super(kind);
  }
}

export function failureMessage(error: unknown) {
  const kind = error instanceof RequestFailure ? error.kind : 'connection';
  return {
    connection: {title: 'Cannot connect', next: 'Check that the local API is running, then retry.'},
    invalid: {title: 'Check your input', next: 'Enter a search topic or choose a valid JSON conversation export, then retry.'},
    server: {title: 'The server could not finish this request', next: 'Retry once. If it happens again, check the Uvicorn log.'},
    private: {title:'Google assist is disabled', next:'Turn Google assist off to search the temporary upload locally.'},
    missing: {title: 'This conversation is unavailable', next: 'Retry, or run a new search in the current collection.'}
  }[kind];
}

export function FailureNotice({error, retry}: {error: unknown; retry: () => void}) {
  const message = failureMessage(error);
  return <div className="failure-notice" role="alert"><div><strong>{message.title}</strong><p>{message.next}</p></div><button onClick={retry}>Retry</button></div>;
}
