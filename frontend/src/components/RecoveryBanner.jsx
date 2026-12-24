import TextButton from './TextButton.jsx';

export default function RecoveryBanner({ t, message, onRetry, onNewChat }) {
  return (
    <div role="alert" className="mb-6 border-b pb-2 text-sm">
      <p className="text-warning">{message}</p>
      <div className="flex flex-wrap gap-x-5">
        <TextButton onClick={onRetry} className="font-medium text-foreground underline">{t.retryConnection}</TextButton>
        <TextButton onClick={onNewChat} className="text-foreground underline">{t.startNewChat}</TextButton>
      </div>
    </div>
  );
}
