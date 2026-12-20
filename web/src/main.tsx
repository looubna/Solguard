import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import App from './App'
import { SignedIn } from './account'
import { LangProvider } from './lang'
import '@fontsource-variable/archivo/wdth.css'
import './index.css'

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <LangProvider>
      <SignedIn>
        <App />
      </SignedIn>
    </LangProvider>
  </StrictMode>,
)
