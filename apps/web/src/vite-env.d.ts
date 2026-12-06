/// <reference types="vite/client" />

interface ImportMetaEnv {
  readonly VITE_NEBULITH_TOKEN?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
