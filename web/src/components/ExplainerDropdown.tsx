import { useId, useState } from 'react'
import { EXPLAINERS, explainerForFingerprint, type Explainer } from '../lib/explainers'

type Props = {
  id?: string
  dim?: string
  fallbackDoc?: string
  explainer?: Explainer
  className?: string
  compact?: boolean
}

export default function ExplainerDropdown({
  id,
  dim,
  fallbackDoc,
  explainer: provided,
  className,
  compact,
}: Props) {
  const [open, setOpen] = useState(false)
  const reactId = useId()
  const panelId = `explainer-${reactId}`

  const explainer =
    provided ||
    (id && EXPLAINERS[id]) ||
    (dim ? explainerForFingerprint(dim, fallbackDoc) : undefined)

  if (!explainer) return null

  return (
    <div className={`explainer ${compact ? 'explainer--compact' : ''} ${className || ''}`.trim()}>
      <button
        type="button"
        className="explainer__toggle"
        aria-expanded={open}
        aria-controls={panelId}
        onClick={() => setOpen((v) => !v)}
      >
        <span className="explainer__prompt">
          {open ? 'Hide explanation' : `About ${explainer.title}`}
        </span>
        <span className={`explainer__chevron ${open ? 'is-open' : ''}`} aria-hidden>
          ▾
        </span>
      </button>
      {open ? (
        <div
          className="explainer__panel"
          id={panelId}
          role="region"
          aria-label={explainer.title}
        >
          <strong className="explainer__title">{explainer.title}</strong>
          <p className="explainer__body">
            <span className="explainer__label">What it means</span>
            {explainer.what}
          </p>
          <p className="explainer__body">
            <span className="explainer__label">How we get it</span>
            {explainer.how}
          </p>
          {explainer.note ? (
            <p className="explainer__note explainer__body">
              <span className="explainer__label">Keep in mind</span>
              {explainer.note}
            </p>
          ) : null}
        </div>
      ) : null}
    </div>
  )
}
