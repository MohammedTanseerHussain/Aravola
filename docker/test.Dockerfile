FROM node:22-bookworm-slim

WORKDIR /app

ENV NODE_ENV=test

COPY package.json package-lock.json ./

RUN npm ci --include=dev

COPY --chown=node:node src ./src
COPY --chown=node:node tests ./tests

USER node

CMD ["npm", "test"]
