export default function Welcome({ t, disabled, onSelect }) {
  return (
    <div className="mb-12 mt-8 text-center sm:mt-12">
      <div className="mx-auto mb-6 h-16 w-16 overflow-hidden rounded-full border border-gray-100 shadow-sm">
        <img src="/logo-128.png" alt="" width="64" height="64" className="h-full w-full object-cover" />
      </div>
      <h1 className="mb-3 text-2xl font-medium tracking-tight text-gray-800 transition-all sm:text-3xl">
        {t.welcome}
      </h1>
      <div className="mx-auto mt-8 flex max-w-2xl flex-wrap justify-center gap-2">
        {t.examples.map((example) => (
          <button
            type="button"
            key={example}
            onClick={() => onSelect(example)}
            disabled={disabled}
            className="rounded-full border border-gray-200 px-4 py-2.5 text-sm text-gray-700 transition-all hover:bg-gray-50 hover:text-gray-900 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {example}
          </button>
        ))}
      </div>
    </div>
  );
}
