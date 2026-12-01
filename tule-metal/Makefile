PREFIX ?= $(HOME)/.local
STRIX := modules/strix
LIBEXEC := $(PREFIX)/libexec/tule-metal

.PHONY: install
install:
	$(MAKE) -C $(STRIX) all
	install -d "$(DESTDIR)$(LIBEXEC)" "$(DESTDIR)$(PREFIX)/bin"
	install -m 755 $(STRIX)/build/strix-metal "$(DESTDIR)$(LIBEXEC)/tulec"
	install -m 644 $(STRIX)/build/*.hsaco "$(DESTDIR)$(LIBEXEC)/"
	printf '%s\n' '#!/bin/sh' 'exec "$(LIBEXEC)/tulec" --kernels "$(LIBEXEC)" "$$@"' > "$(DESTDIR)$(PREFIX)/bin/tulec"
	chmod 755 "$(DESTDIR)$(PREFIX)/bin/tulec"
