"""What the voice agent and the site share. Names both must agree on are here."""

# The agent's name on LiveKit. telephony/dispatch-rule.json sends phone calls to it too.
AGENT_NAME = "ai-coding-hotline"

# The site's one public address. Not a request's, which can be a preview's.
SITE = "https://ai-coding-hotline.vercel.app"

# The agent puts the goodbye it is about to say into this participant attribute, so the
# talk page can show why a call ended.
GOODBYE_ATTRIBUTE = "hotline.goodbye"

# The agent puts the caller's free seconds today, as this call began, here, so the talk page
# can show what is left after it. Empty when that isn't known or a pack is in use.
FREE_SECONDS_ATTRIBUTE = "hotline.free_seconds"

# The agent puts the moments this call's answers came from here (hotline.sources.links), so
# the talk page can link to them.
SOURCES_ATTRIBUTE = "hotline.sources"
