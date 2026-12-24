export default function RecoveryBanner({ t, message, onRetry, onNewChat }) {
  return (
    <div role="alert" className="mb-6 rounded-xl border border-gray-200 p-4 text-sm">
      <p>{message}</p>
      <button type="button" onClick={onRetry} className="mr-4 mt-3 underline">{t.retryConnection}</button>
      <button type="button" onClick={onNewChat} className="mt-3 underline">{t.startNewChat}</button>
    </div>
  );
}
